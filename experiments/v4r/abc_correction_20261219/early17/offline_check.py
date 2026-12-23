"""Portable, read-only audit. Use Python 3.10+ and the original NumPy 1.26.4 runtime, without the simulator."""
import gzip
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict

BACKBONE = "10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47"
PANEL = "5a5c04412b4454f01cc95c34b394fdb70784c110ad0019fcf44513bc66236170"
PHYSICS = "89781e2350194faf76cbb74b285810670ea02bc086ae3c0eec331590761e18a9"
CORE = "dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd"
ALL_PANELS = "a602f4835fd01220232d9a8fbd4647d8ad13135f44ab7a83a33847662809c16d"
DESIGN = "c0ea9379539b992fd930586c3f8c3f78c461c5d61a7a46195484809fcccffef3"
TOTAL = 3723
TIMES = (0,48,96,192,384,528,912)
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
    return json.loads(b, object_pairs_hook=unique, parse_constant=reject_nonfinite)


def reject_nonfinite(value):
    raise ValueError("nonfinite JSON constant "+value)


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
    margins = s["minimum_margins"]
    check(r["min_margin"] == last[11] and bool(margins)==bool(committed) and
          (not margins or abs(min(margins.values())-last[11])<=1e-7), "constraint margin")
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
    cl0 = d["relay"]["lift"][1]
    check(cl0 == d["relay"]["lift"][0] and abs(cl0-d["trace"][0][1][16]/10)<1e-12, "initial lift")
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



def forecast(head, item, cols):
    _, obs, plan = item
    inputs = [obs[j] for j in cols] + plan
    z = [(x-mu)/sd for x,mu,sd in zip(inputs,head["mu"],head["sd"],strict=True)]
    pred = [100*obs[j+13] + math.fsum(a*b[j] for a,b in zip(z,head["coef"],strict=True))
            + head["bias"][j] for j in range(2)]
    return z,pred


def best(head, coord, setting, skip=None):
    """Return the best positive local advantage. Exclude the row when checking continuation labels."""
    def distance(j):
        v = head["pool"][j]
        return ((coord[0]-v[0])/8.)**2 + ((coord[1]-v[1])/22.)**2
    near = sorted((i for i in range(len(head["pool"])) if i!=skip),key=distance)[:setting["k"]]
    weights = [1./(.5+distance(i)) for i in near]
    scores = [math.fsum(w*q for w,q in zip(weights,col,strict=True))/math.fsum(weights)
              for col in zip(*(head["gain"][i] for i in near),strict=True)]
    check(len(scores)==len(head["names"]), "score width")
    top = max(scores)
    return head["names"][scores.index(top)] if top>setting["threshold"] else "base"


def replay_scores(head, item, cols, setting):
    """Reproduce the binary64 contraction order, with independent exact-column checks."""
    import numpy as np
    obs,plan = item[1:]
    x = np.asarray([obs[i] for i in cols]+plan, dtype=np.float64)
    z = (x-head["mu"])/head["sd"]
    loc = 100*x[11:13]+z@np.asarray(head["coef"])+head["bias"]
    _,reference = forecast(head,item,cols)
    check(max(abs(a-b) for a,b in zip(loc,reference,strict=True))<1e-8,"comparison forecast")
    distances=np.sum(((np.array(head["pool"])-loc)/[8.,22.])**2,axis=1)
    near=np.argsort(distances,kind="stable")[:setting["k"]]
    weights=1./(.5+distances[near])
    weights/=weights.sum()
    gain=np.asarray(head["gain"])[near]
    values=weights@gain
    idx=int(np.argmax(values))
    chosen=head["names"][idx] if values[idx]>setting["threshold"] else "base"
    other=best(head,reference,setting)
    tied=[m for j,m in enumerate(head["names"]) if np.array_equal(gain[:,j],gain[:,idx])]
    if chosen!=other:
        check(chosen in tied and other in tied, "nonidentical gains disagree with independent summation")
    return chosen,loc.tolist(),other,tied,values.tolist()

def first_intervention(trace, rule, spec):
    for t in TIMES:
        if len(trace)<=t//48:
            break
        item = trace[t//48]
        head = rule["heads"][str(t)]
        if item[1][17:19]!=[0.,1.] or not head["names"]:
            continue
        name,coord,_,_,_ = replay_scores(head,item,spec["cols"],rule["setting"])
        if name!="base":
            return name,coord
    return "base",None


def fit_labels(rule, spec, traces, rows):
    """Check ridge normal equations, eligible schedules and backward continuation rewards."""
    check(rule["mode"]=="learned" and set(rule["heads"])==set(map(str,TIMES)), "clock keys")
    setting = rule["setting"]
    continuations = {k:rows["base"][k]["G"] for k in FIT}
    for t in reversed(TIMES):
        head = rule["heads"][str(t)]
        allowed = [m for m,w in sorted(spec["schedules"].items()) if w[0]==t and
                   not any(row["failed"] or row["physical"] for row in rows[m].values())]
        keys = [k for k in FIT if len(traces[k])>t//48 and not rows["base"][k]["failed"] and
                traces[k][t//48][1][17:19]==[0.,1.]]
        check(head["names"]==(allowed if len(keys)>=2 else []),"eligibility")
        if not head["names"]:
            continue
        check(len(head["pool"])==len(head["gain"])==len(keys) and min(head["sd"])>=1e-6, "training support")
        residuals = []
        for i,k in enumerate(keys):
            z,pred = forecast(head,traces[k][t//48],spec["cols"])
            check(max(abs(a-b) for a,b in zip(pred,head["pool"][i],strict=True))<1e-8, "fit projection")
            residuals.append((z,[pred[j]-rows["base"][k][field] for j,field in enumerate(("dd","dv"))]))
            check(head["gain"][i]==[rows[m][k]["G"]-continuations[k] for m in allowed],"advantage labels")
            if setting["wait"]:
                pick = best(head,head["pool"][i],setting,i)
                if pick!="base":
                    continuations[k] = rows[pick][k]["G"]
        for j in range(2):
            check(abs(math.fsum(e[j] for z,e in residuals))<1e-6,"ridge intercept")
            for a,coef in enumerate(head["coef"]):
                check(abs(math.fsum(z[a]*e[j] for z,e in residuals)+spec["ridge"]*coef[j])<1e-5,
                      "ridge stationarity")


def selection_scores(selection, spec, rule, rows):
    """Rescore stored out-of-fold choices and verify the predeclared ordering on all 120 fit tasks."""
    names = ["base",*sorted(spec["schedules"])]
    def assess(choices):
        chosen = {k:rows[m][k] for k,m in zip(FIT,choices,strict=True)}
        return dict(hits=sum(r["hit"] for r in chosen.values()),
                    G=math.fsum(r["G"] for r in chosen.values())/len(FIT),
                    fail=[k for k,r in chosen.items() if r["failed"]],
                    violations=[k for k,r in chosen.items() if r["physical"]],
                    loss=sum(rows["base"][k]["hit"] and not r["hit"] for k,r in chosen.items()),
                    rescued=sum(not rows["base"][k]["hit"] and r["hit"] for k,r in chosen.items()),picked=choices)
    fixed = {m:assess([m]*len(FIT)) for m in names}
    def rank(s):
        safe = all(len(s[f])<=len(fixed["base"][f]) for f in ("fail","violations"))
        return safe,s["hits"],s["G"],-s["loss"]
    check(selection["fit"]==FIT and selection["fixed"]==fixed and
          selection["constant"]==max(names,key=lambda m:rank(fixed[m])), "fixed reference")
    cv = selection["cv"]
    for s,setting in zip(cv,spec["settings"],strict=True):
        check(s==dict(setting=setting,**assess(s["picked"])),"fold score")
    i = max(range(len(cv)),key=lambda j:rank(cv[j]))
    check(rank(cv[i])[0] and i==selection["chosen"] and cv[i]["setting"]==rule["setting"] and
          selection["train"]==assess(selection["train"]["picked"]),"model selection")


def check_cloud(read, obj, files, idx, protocol, done, frozen):
    key = digest(protocol)
    job = str(done["job"])
    check(re.fullmatch(r"[1-9]\d*",job) and read("output/cloud/job.id").decode().split(";")[0].strip()==job,
          "job identity")
    check(key==done["trained"]==frozen["run"]==idx["protocol"] and
          done["model"]==frozen["sha256"]==without_hash(frozen)==idx["model"], "checkpoint identity")
    check(protocol["workers"]==96 and done["job"]==idx["job"] and
          done["flights"]==idx["flights"]==TOTAL==protocol["n"] and done["accessed_test"] is False and
          done["fit_replay"]==120 and done["reload"]==3 and done["schedules"]==22,"run identity")
    allocation = obj(f"output/allocation_{job}.json")
    check(allocation["job"]==done["job"] and allocation["protocol"]==key and
          len(set(allocation["affinity"]))>=96 and 1<=done["workers"]<=96, "allocation")
    check(obj("output/cloud/preflight_early.json")==protocol and
          read("output/cloud/revision.txt").decode().strip()==protocol["run_source"]==idx["experiment"]==
          "807f028fc8c1bdf6b72b8e0d84d570b4dafc2ef7", "preflight or training revision")
    for source in (protocol, frozen):
        for fname,h in source["files"].items():
            check(files["early17/"+fname]==h,"source "+fname)
    for manifest in ("launch","early","checkpoint"):
        lines = read("output/cloud/"+manifest+".sha256").decode().splitlines()
        for line in lines:
            h,fname = line.split("  ")
            check(files[fname]==h, "cloud input "+fname)
    accounting = read("output/cloud/accounting.txt").decode().splitlines()
    check(any(line.startswith(job+"|COMPLETED|96|") and line.split("|")[4]=="0:0" for line in accounting)
          and read("output/cloud/exit").strip()==b"0","cloud completion")
    stdout = read("output/cloud/slurm-"+job+".out").decode().splitlines()
    check("VERIFIED_EARLY17" in stdout and any(s.startswith(f"COMPLETE {TOTAL} ") for s in stdout),
          "missing completion line")
    log = {}
    workers = set()
    for line in stdout:
        if not line.startswith("FLIGHT "):
            continue
        _,tag,number,size,count,name,k,hit,category,pid,seconds,elapsed = line.split()
        flight = (tag,name,int(k))
        check(flight not in log and int(count)==len(log)+1, "scheduler duplicates")
        log[flight] = (int(hit),category)
        workers.add(pid)
    check(len(log)==TOTAL and len(workers)==done["workers"], "logged workers and flights")
    return log


def check_panels(obj, protocol):
    panels = obj("output/cohorts.json")
    check(digest(panels)==protocol["cohorts"]==ALL_PANELS, "cohort identity")
    original = obj("sealed/cohorts.json")
    check(digest(original)==PANEL and all(panels[m]==v for m,v in original.items()),"old panels")
    ids = {group:[r["scenario"]["seed"] for r in group_rows] for group,group_rows in panels.items()}
    cases = {r["scenario"]["seed"]:r for group_rows in panels.values() for r in group_rows}
    check(len(cases)==400 and ids["fit"]==FIT and ids["repeat"]==list(range(45386000,45386120)),
          "cohort sizes")
    points = [(cases[k]["target"]["range_km"],cases[k]["target"]["speed_mps"]) for k in ids["repeat"]]
    check(points[::2]==points[1::2] and len(set(points))==60 and
          all(2225<=a<2275 and 1400<=b<1500 for a,b in points), "paired replication panel")
    return cases,ids


def prefix(d,t):
    return digest([d[f][:t//dt+int(f in ("trace","plans"))] for f,dt in
                   (("steps",3),("execution",3),("requests",12),("trace",48),("plans",48))])


def activation(d,rule,spec):
    log = d["relay"]
    active = log["active"]
    check(len(d["trace"])==len(d["plans"]), "trace count")
    for i,((t,obs,raw),(tp,plan)) in enumerate(zip(d["trace"],d["plans"])):
        check(t==tp==48*i and len(obs)==30 and math.isclose(obs[3],t/1200,abs_tol=1e-9) and
              all(abs(x-y)<=1e-12 for x,y in zip(raw,plan,strict=True)), "proposal or clock")
    if rule["mode"]=="learned":
        name,coord = first_intervention(d["trace"],rule,spec)
    else:
        name,coord = rule.get("name","base"),None
    if name=="base":
        check(active is None and not log["samples"],"spurious intervention")
    else:
        t,n = spec["schedules"][name]
        check(active and active[0]==t and active[2]==[.25,n,0.,0.,0.],"wrong intervention")
        if coord is None:
            check(active[1] is None,"forced activation")
        else:
            check(max(abs(a-b) for a,b in zip(coord,active[1],strict=True))<1e-8,"activation forecast")
        for sample in log["samples"]:
            clock = sample[0]
            check(t<=clock<t+n and d["requests"][int(clock//12)]["requested_w"]==0,
                  "intervention outside selected window")
    return name


def verify_archive(read, obj, files, idx):
    protocol = obj("output/protocol.json")
    done = obj("output/complete.json")
    frozen = obj("output/frozen.json")
    sel = obj("output/selection.json")
    key = digest(protocol)
    logged = check_cloud(read,obj,files,idx,protocol,done,frozen)
    cases,ids = check_panels(obj,protocol)
    parent = obj("sealed/policies/final.json")
    ref = obj("sealed/protocol.json")
    check(digest(ref)=="8c1eae5dd936021210384f494d839582e5bee1502f2b1727b13588ff9d545da5" and
          idx["physics_commit"]==ref["core"]==CORE and protocol["physics"]==ref["archived_physics"]==PHYSICS,
          "physics or parent protocol")
    check(parent==frozen["backbone"] and without_hash(parent)==parent["sha256"]==protocol["parent"]==BACKBONE,
          "backbone")
    spec = protocol["search"]
    check(spec["seed"]==idx["seed"]==17 and spec["test"] is False and protocol["fit"]==FIT and
          protocol["design"]==digest(spec)==DESIGN and len(spec["schedules"])==22 and
          digest(sel)==frozen["training"] and done["constant"]==sel["constant"], "frozen training identity")
    schedules = spec["schedules"]
    rules = {"base":{"mode":"base"}, "final":frozen["rule"], "reload":frozen["rule"]}
    rules.update({m:dict(mode="forced",name=m) for m in schedules})
    rules["constant"] = rules[sel["constant"]]
    policy_hash = {}
    for role,rule in rules.items():
        policy = obj(f"output/policies/{role}.json")
        check(policy==dict(role=role,key=key,parent=BACKBONE,rule=rule),"policy "+role)
        policy_hash[role] = digest(policy)
    rows = defaultdict(dict)
    flights,paths,prefixes,traces = set(),{},{},{}
    selected = {}

    def batch(tag, roles, seeds):
        receipt = obj(f"output/receipts/{tag}.json")
        check(receipt["protocol"]==key and receipt["tag"]==tag and set(receipt["records"])==set(roles),
              tag+" scope")
        for role in roles:   # Base must always be checked before the paired trajectories.
            records = receipt["records"][role]
            check([r["seed"] for r in records]==seeds, f"{tag} {role} seed mismatch")
            for r in records:
                k = r["seed"]
                name = f"output/flights/{role}/{k}.json.gz"
                check(name not in flights and files[name]==r["sha256"],name)
                flights.add(name)
                try:
                    z = obj(name)
                    hit = record(z,role,cases[k],key,policy_hash[role],parent,ref["cfg"]["actions"])
                    d = z["data"]
                    a = d["row"]
                    log = d["relay"]
                    check(logged.pop((tag,role,k))==(int(hit),a["failure_category"]), "job log mismatch")
                    check(r["hit"] is hit and r["physical"] is a["physical_violation"] and
                          r["failed"] is a["failed"] and r["category"]==a["failure_category"] and
                          r["G"]==a["G"] and r["seconds"]==a["wall_s"] and r["dd"]==a["dD_km"] and
                          r["dv"]==a["dV_mps"], "receipt")
                    check(r["active"]==log["active"] and r["touched"]==log["touched"]==len(log["samples"]) and
                          r["different"]==log["different"]==sum(x[4]!=x[5] for x in log["samples"]), "selection")
                    which = activation(d,rules[role],spec)
                    paths[role,k] = digest([d[f] for f in ("plans","steps","execution","requests","certified_cl_values")])
                    if role=="base":
                        traces[k] = d["trace"]
                        for t in TIMES:
                            prefixes[k,t] = prefix(d,t)
                    elif which=="base":
                        check(paths[role,k]==paths["base",k], "untreated flight changed")
                    else:
                        t = schedules[which][0]
                        check(prefixes[k,t]==prefix(d,t), "counterfactual prefix drift")
                    if role=="final":
                        selected[k] = which
                except Exception as exc:
                    raise ValueError(name+" verification failed") from exc
                rows[role][k] = r
        print(tag,"verified",len(roles)*len(seeds),flush=True)

    batch("baseline",["base"],FIT)
    batch("actions",sorted(schedules),FIT)
    selection_scores(sel,spec,frozen["rule"],rows)
    fit_labels(frozen["rule"],spec,traces,rows)
    batch("fit",["final"],FIT)
    replay = obj("output/replay.json")
    check(replay=={str(k):selected[k] for k in FIT} and
          [selected[k] for k in FIT]==sel["train"]["picked"] and
          all(paths["final",k]==paths[selected[k],k] for k in FIT), "selected training replay")
    chosen = [k for k in FIT if selected[k]!="base"]
    reload_seeds = (chosen+[k for k in FIT if k not in chosen])[:3]
    batch("reload",["reload"],reload_seeds)
    check(all(paths["reload",k]==paths["final",k] and rows["reload"][k]["active"]==rows["final"][k]["active"]
              for k in reload_seeds), "reload drift")
    for part in ("hold","dev","repeat"):
        group = ids[part]
        batch(part,["base","constant","final"],group)
        pairs = Counter((rows["base"][k]["hit"],rows["final"][k]["hit"]) for k in group)
        print(part,*(f"{role}={sum(rows[role][k]['hit'] for k in group)}/{len(group)}"
                     for role in ("base","constant","final")),
              "gain",pairs[False,True],"loss",pairs[True,False],flush=True)
    check(not logged and flights=={n for n in files if n.startswith("output/flights/")} and len(flights)==TOTAL,
          "missing or extra flights")
    print("VERIFIED",len(flights),"flights",len(files),"members")


def verify(path):
    with zipfile.ZipFile(path) as z:
        def obj(name):
            b = z.read(name)
            return parse(gzip.decompress(b) if name.endswith(".gz") else b)
        idx = obj("manifest.json")
        files = idx["files"]
        names = z.namelist()
        check(idx["schema"]=="early17_evidence/1" and len(set(names))==len(names)==len(files)+1 and
              set(names)==set(files)|{"manifest.json"} and len(set(p.casefold() for p in names))==len(names),
              "ZIP inventory")
        for n,h in files.items():
            check(safe(n) and sha(z.read(n))==h,"member "+n)
        verify_archive(z.read,obj,files,idx)


if __name__=="__main__":
    verify(sys.argv[1])
