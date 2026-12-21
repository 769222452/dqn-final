"""Reproduce the fixed-duration diagnostic. Run with no inherited runtime overrides."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import time
import traceback
import multiprocessing as mp

import run
from return_study.records import put,encode,require,digest,store
from timing_study.protocol import freeze
from timing_study.pool import init,run_one,STARTS,ARMS


def execute(out,history,workers,check):
    require(1<=workers<=6 and not out.is_relative_to(history)
            and not out.is_relative_to(run.HERE.parents[2]) and not out.is_relative_to(run.ROOT),
            "independent output root and local worker count required")
    spec=freeze(history)
    ident=digest(spec)
    print(ident,flush=True)
    marker=out/"timing.json"
    require(marker.exists() or (not check and (not out.exists() or not any(out.iterdir()))),
            "unbound folder")
    put(marker,encode(dict(identity=ident,spec=spec)))
    pending=deque((c["case_id"],None,0,0,None) for c in spec["cases"])
    active={}
    rows=[]
    missing=[]
    with (out/"events.jsonl").open("ab",buffering=0) as log, ProcessPoolExecutor(
            workers,mp_context=mp.get_context("spawn"),initializer=init,
            initargs=(out,history,spec,ident,check)) as pool:
        while pending or active:
            while pending and len(active)<2*workers:
                job=pending.popleft()
                active[pool.submit(run_one,job)]=job
            for future in wait(active,return_when=FIRST_COMPLETED).done:
                job=active.pop(future)
                event=dict(job=job,time=time.time())
                try:
                    r,cached=future.result()
                except BaseException:
                    for f in active:
                        f.cancel()
                    log.write(encode(dict(event,error=traceback.format_exc()))+b"\n")
                    raise
                rows.append(r)
                log.write(encode(dict(event,cached=cached,receipt=r["record_sha256"]))+b"\n")
                if r["split"]=="fit" and r["t"] is None:
                    for tick in STARTS:
                        if tick in r["reached"]:
                            pending.extend((r["case_id"],tick,d,l,r["record_sha256"]) for d,l in ARMS)
                        else:
                            missing.append([r["case_id"],tick,r["failure_category"]])
                if len(rows)%10==0 or not (pending or active):
                    print(len(rows),"verified;",len(active)+len(pending),"queued",flush=True)
    require(digest(freeze(history))==ident,"experiment changed during collection")
    rows.sort(key=lambda r:(r["case_id"],r["t"] or 0,r["length"],r["direction"]))
    require(len(rows)==24+(8*len(STARTS)-len(missing))*len(ARMS)
            and len(set(r["record_sha256"] for r in rows))==len(rows),"incomplete collection")
    target=out/"ledger.json.gz"
    require(not check or target.exists(),"missing ledger")
    print("ledger",store(target,ident,"ledger",dict(rows=rows,missing=sorted(missing))),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--history",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    execute(a.out.resolve(),a.history.resolve(),a.workers,a.verify)
