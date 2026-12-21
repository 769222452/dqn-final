"""Resumable, isolated paired evaluation. Old cases use exact previously flown v12 receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import subprocess
import time
import traceback

import run
from energy_control import SETTINGS,simulate,validate,summarize_mach
from energy_compare import compare
from return_study import cohorts
from return_study.identity import policies
from return_study.records import encode,digest,sha,put,require,store,load
from return_study.diagnose import csvfile
from timing_study.protocol import freeze
from timing_study.analysis import raw_timing,index,panel_contrasts
from edge_check import design as edge_design

ARMS={"fit":["base","brake","joint"],"low":["base","joint"],
      "edge":["base","margin","joint"],"fresh":["base","joint"]}
SRC=["energy_control.py","energy_run.py","energy_compare.py"]
FIRST=43_920_000
LEDGERS=["cc2884567ac9bbbe13e5ee74603a58b04e19f7df9d0461d5ee83a963a4ee931f",
         "883ebc8e9fbbdf42aad1cf78143694113e45cfd3761cc8e057dd0623c06a0b5f"]


def fresh(cases):
    blocked,points,bins=cohorts._archive()
    protected=[*cohorts.CFG["v4r"]["splits"].values(),cohorts.P["test_scenario_range"],
               *cohorts.paired_design.TRAIN.values(),cohorts.paired_design.DEV,(1_000_000,1_200_399),
               *(v for k,v in cohorts.CFG["seeds"].items() if k!="training_runs")]
    require(all(FIRST+4<a or b<FIRST for a,b in protected),"reserved seeds")
    for c in cases+[x for size in ("full","smoke") for g in cohorts.make(size).values() for x in g]:
        blocked.add(c["scenario"]["seed"])
        points.add((c["target"]["range_km"],c["target"]["speed_mps"]))
    pool=cohorts.paired_design._draw(cohorts.CFG,FIRST)["M"]
    selected=[]
    for d0,d1,v0,v1 in ((1830,1970,1075,1130),(2150,2260,1110,1230)):
        x,y=next((x,y) for x,y in pool if d0<=x<d1 and v0<=y<v1 and (x,y) not in points)
        selected.append((x,y,"M",*cohorts._support(x,y,bins)))
    out=[]
    for seed in range(FIRST,FIRST+5):
        require(seed not in blocked,"weather leakage")
        for slot,target in enumerate(selected):
            c=cohorts._case("fresh",seed,slot,target)
            c["target_id"]=c["target"]["name"]=f"fresh_goal_{slot}"
            out.append(c)
    return out


def protocol(home):
    history=home/"return_cross"
    all_cases=[]
    references={}
    for n,(directory,setup) in enumerate((("return_timing",freeze),("return_timing_edge",edge_design))):
        s,i,data,sig=raw_timing(home/directory)
        require(sig==LEDGERS[n] and digest(setup(history))==i,"old study drift")
        refs,forks=index(s,data["rows"],data["missing"])
        panel_contrasts(s,refs,forks)
        for c in s["cases"]:
            key=c["case_id"]
            references[key]=dict(parent=refs[key]["record_sha256"],directory=directory,study=i,
                                  panel=c["split"] if not n else "edge")
            all_cases.append(c)
    all_cases.extend(fresh(all_cases))
    require(len(all_cases)==len({x["case_id"] for x in all_cases})==38,"case overlap")
    def git(*args):
        return subprocess.check_output(["git","-C",str(run.HERE),*args]).decode().strip()
    require(not git("status","--porcelain","--",*SRC) and
            not git("diff","--name-only","f8a4c07","--","timing_study","edge_check.py","run.py","return_study"),
            "unfrozen driver")
    return dict(schema="energy-v1",cases=all_cases,references=references,arms=ARMS,
                files={k:sha((run.HERE/k).read_bytes()) for k in SRC},settings=SETTINGS,
                revision=git("log","-1","--format=%H","--",*SRC),
                parent_ledgers=LEDGERS,solver=s["solver"],policy=s["policy"],history=s["history"],
                seconds=8,training=False,design="paired engineering diagnosis; no model selection",
                fields=5,first=FIRST)


def init(home,out,spec,verify):
    global H,O,S,P,CHECK,IDENT
    H,O,S,CHECK=home,out,spec,verify
    IDENT=digest(spec)
    P=policies(home/"return_cross")["v12"]
    require(P["sha256"]==spec["policy"] and
            all(sha((run.HERE/k).read_bytes())==v for k,v in spec["files"].items()),"worker drift")


def row(c,panel,arm,x,sig,src):
    r=x["row"]
    stats=r["evidence_stats"]
    m=summarize_mach(x["transactions"],stats)
    edits=[req for req in x["requests"] if req["action"]!=req.get("original",req["action"])]
    blocked=x.get("screen",[])
    times={p["t"] for p in blocked}
    return dict(case_id=c["case_id"],scenario_id=c["scenario_id"],target_id=c["target_id"],panel=panel,
                arm=arm,receipt=sig,source=src,goal_km=c["target"]["range_km"],goal_mps=c["target"]["speed_mps"],
                oracle_attempts=stats["oracle_attempts"],oracle_accepted=stats["oracle_accepted"],
                blocked=len(blocked),screened_steps=len(times),
                replacements=sum(e["committed"] and e["t"] in times for e in x["execution"]),
                first_edit=edits[0]["t"] if edits else None,edited=len(edits),
                cl_edits=sum(q["action"]//6!=q["original"]//6 for q in edits),
                w_edits=sum(q["action"]%6!=q["original"]%6 for q in edits),
                **m,**{k:r[k] for k in ("G","hit","failure_category","reason","t_end","wall_s",
                                         "dD_km","dV_mps","n_switches","min_margin","range_km","V_end")})


def one(job):
    c,panel,arm=job
    cid=c["case_id"]
    key=dict(case=digest(c),policy=S["policy"])
    if arm=="base" and panel!="fresh":
        ref=S["references"][cid]
        x,sig=load(H/ref["directory"]/"flights"/cid/"parent.json.gz",ref["study"],key)
        require(sig==ref["parent"] and x["row"]["case_id"]==cid and
                x["row"]["controller"]["policy_sha256"]==S["policy"],"wrong historical receipt")
        return row(c,panel,arm,x,sig,"archived"),True
    key.update(arm=arm,panel=panel)
    f=O/"flights"/cid/(arm+".json.gz")
    cached=f.exists()
    if not cached:
        require(not CHECK,"missing result")
        x=simulate(c,P,arm)
        store(f,IDENT,key,x)
    x,sig=load(f,IDENT,key)
    validate(x,c,P,arm)
    return row(c,panel,arm,x,sig,"new"),cached


def schedule(spec):
    work=[]
    for c in spec["cases"]:
        p=spec["references"].get(c["case_id"],{}).get("panel","fresh")
        for a in ARMS[p]:
            work.append((c,p,a))
    require(len(work)==88,"protocol denominator changed")
    def key(job):
        c,p,a=job
        return (0 if p=="edge" or (p=="low" and c["slot"]<2) else
                1 if p=="fresh" and c["slot"]==0 else 2,c["case_id"],a)
    return sorted(work,key=key)


def main(home,name,workers,verify):
    require(1<=workers<=6 and name in ("energy_v1",),"invalid worker or output")
    dest=home/name
    s=protocol(home)
    ident=digest(s)
    marker=dest/"protocol.json"
    require(marker.exists() or (not verify and not dest.exists()),"unbound output")
    put(marker,encode(dict(identity=ident,spec=s)))
    print(ident,flush=True)
    work=schedule(s)
    results=[]
    with (dest/"events.jsonl").open("ab",buffering=0) as log, ProcessPoolExecutor(
            workers,mp_context=get_context("spawn"),initializer=init,initargs=(home,dest,s,verify)) as pool:
        active={pool.submit(one,job):job for job in work}
        for f in as_completed(active):
            c,p,a=active[f]
            event=dict(case_id=c["case_id"],panel=p,arm=a,timestamp=time.time(),verify=verify)
            try:
                r,cached=f.result()
            except BaseException:
                log.write(encode(dict(event,error=traceback.format_exc()))+b"\n")
                for pend in active:
                    pend.cancel()
                raise
            results.append(r)
            log.write(encode(dict(event,cached=cached,row=r))+b"\n")
            print(len(results),p,r["case_id"],a,r["failure_category"],r["blocked"],flush=True)
    results.sort(key=lambda r:(r["panel"],r["case_id"],r["arm"]))
    require(len(results)==len({v["receipt"] for v in results})==len(work)
            and digest(protocol(home))==ident,"run changed")
    table=compare(results)
    for name,data in (("pairs",results),("comparison",table)):
        csvfile(dest/(name+".csv"),data,list(data[0]))
    ledger=dest/"ledger.json.gz"
    require(not verify or ledger.exists(),"no ledger")
    print(store(ledger,ident,"ledger",dict(rows=results,table=table)),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--home",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=5)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    main(a.home.resolve(),"energy_v1",a.workers,a.verify)
