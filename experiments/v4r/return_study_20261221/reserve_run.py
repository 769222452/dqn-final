"""Exploratory follow-up. Same 38 scenarios; supplementary paired baseline data from energy_v1."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
import subprocess
import time
import traceback

import energy_run as v1
from reserve_control import RULE,simulate,validate
from return_study.records import require,load,encode,unpack,sha,digest,put,store
from return_study.diagnose import csvfile

PARENT="71b1eb0fd324a1011306ebeb1beeb237325c5eaf193eb9824466f36782dcfe07"
FILES=["reserve_control.py","reserve_run.py"]


def setup(home):
    p=unpack((home/"energy_v1/protocol.json").read_bytes())
    require(p["identity"]==PARENT==digest(p["spec"])==digest(v1.protocol(home)),"unexpected first experiment")
    def git(*argv):
        return subprocess.check_output(["git","-C",str(v1.run.HERE),*argv]).decode().strip()
    require(not git("status","--porcelain","--",*FILES),"pending modifications")
    return dict(schema="reserve-v2",parent=PARENT,rule=RULE,study=p["spec"],
                revision=git("log","-1","--format=%H","--",*FILES),
                files={f:sha((v1.run.HERE/f).read_bytes()) for f in FILES},
                note="adaptive after inspecting initial short and edge tasks, exploratory only")


def init(home,out,spec,check):
    global IDENT,DEST
    v1.init(home,home/"energy_v1",spec["study"],True)
    require(all(sha((v1.run.HERE/f).read_bytes())==h for f,h in spec["files"].items()),"source changed")
    IDENT,DEST=digest(spec),out


def task(job):
    c,panel,check=job
    path=DEST/"flights"/c["case_id"]/"bounded.json.gz"
    key=dict(case=digest(c),policy=v1.P["sha256"],arm="bounded",panel=panel)
    cached=path.exists()
    if not cached:
        require(not check,"missing bounded flight")
        store(path,IDENT,key,simulate(c,v1.P))
    x,sig=load(path,IDENT,key)
    validate(x,c,v1.P)
    row=v1.row(c,panel,"bounded",x,sig,"new")
    row.update(alt_blocks=sum(q["altitude"] for q in x["screen"]),
               mach_blocks=sum(q["mach"] for q in x["screen"]))
    return row,cached


def slots(home,workers):
    # The first job originally has five workers. Do not oversubscribe the six cores.
    done=set()
    with (home/"energy_v1/events.jsonl").open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                continue
            x=unpack(line.strip())
            if "row" in x and x["row"]["source"]=="new":
                done.add((x["case_id"],x["arm"]))
    return max(1,min(workers,6-(60-len(done))))


def main(home,workers,check):
    require(1<=workers<=5,"too many workers")
    spec=setup(home)
    identity=digest(spec)
    out=home/"reserve_v2"
    marker=out/"protocol.json"
    require(marker.exists() or (not check and not out.exists()),"unbound output")
    put(marker,encode(dict(identity=identity,spec=spec)))
    print(identity,flush=True)
    queue=deque((c,p,check) for c,p,a in v1.schedule(spec["study"]) if a=="base")
    require(len(queue)==38,"wrong panel")
    active={}
    results=[]
    with (out/"events.jsonl").open("ab",buffering=0) as f, ProcessPoolExecutor(
            workers,mp_context=get_context("spawn"),initializer=init,initargs=(home,out,spec,check)) as pool:
        while active or queue:
            capacity=slots(home,workers)
            while queue and len(active)<capacity:
                job=queue.popleft()
                active[pool.submit(task,job)]=job
            for future in wait(active,timeout=12,return_when=FIRST_COMPLETED)[0]:
                c,panel,_=active.pop(future)
                event=dict(timestamp=time.time(),case_id=c["case_id"],panel=panel,verify=check)
                try:
                    row,cached=future.result()
                except BaseException:
                    f.write(encode(dict(event,error=traceback.format_exc()))+b"\n")
                    for item in active:
                        item.cancel()
                    raise
                f.write(encode(dict(event,row=row,cached=cached))+b"\n")
                results.append(row)
                print(len(results),c["case_id"],row["failure_category"],row["blocked"],flush=True)
    require(len(results)==len({r["receipt"] for r in results})==38 and digest(setup(home))==identity,
            "incomplete or stale")
    data=sorted(results,key=lambda x:(x["panel"],x["case_id"]))
    ledger=out/"ledger.json.gz"
    require(not check or ledger.exists(),"missing ledger")
    print(store(ledger,identity,"ledger",dict(rows=data)),flush=True)
    csvfile(out/"bounded.csv",data,list(data[0]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--home",type=Path,required=True)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    main(args.home.resolve(),args.workers,args.verify)
