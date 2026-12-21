"""Separate descriptive check near the lower target speed edge. Never pool with primary data."""
import argparse
from pathlib import Path
import time
import run

from return_study import cohorts
from return_study.records import put,encode,digest,require,sha,store
from timing_study.protocol import freeze
from timing_study.pool import init,run_one
from timing_study.analysis import low_report
from return_study.diagnose import csvfile

SEED=43_910_000


def design(history):
    p=freeze(history)
    blocked,points,bins=cohorts._archive()
    for c in p["cases"]+[
        x for size in ("full","smoke") for group in cohorts.make(size).values() for x in group
    ]:
        blocked.add(c["scenario"]["seed"])
        points.add((c["target"]["range_km"],c["target"]["speed_mps"]))
    d,v=next((x,y) for x,y in cohorts.paired_design._draw(cohorts.CFG,SEED)["M"]
             if 1800<=x<1860 and 1050<=y<1052 and (x,y) not in points)
    cases=[]
    for sid in range(SEED,SEED+4):
        require(sid not in blocked,"weather overlap")
        c=cohorts._case("low",sid,0,(d,v,"M",*cohorts._support(d,v,bins)))
        c["target"]["name"]=c["target_id"]="supplementary_low_edge"
        cases.append(c)
    return dict(p,cases=cases,schema="edge/1",scope="exploratory only, after 14/16 low flights",
                script_sha256=sha(Path(__file__).read_bytes()),arms=[],starts=[])


def main(out,history,check):
    p=design(history)
    ident=digest(p)
    marker=out/"timing.json"
    require(marker.exists() or (not check and not out.exists()),"unbound directory")
    put(marker,encode(dict(identity=ident,spec=p)))
    init(out,history,p,ident,check)
    rows=[]
    with (out/"events.jsonl").open("ab",buffering=0) as f:
        for c in p["cases"]:
            item,hit=run_one((c["case_id"],None,0,0,None))
            rows.append(item)
            f.write(encode(dict(receipt=item["record_sha256"],cached=hit,timestamp=time.time()))+b"\n")
            print(c["case_id"],item["failure_category"],item["nominal_min"],item["truth_min"],flush=True)
    ledger=out/"ledger.json.gz"
    require(not check or ledger.exists(),"missing receipt ledger")
    store(ledger,ident,"ledger",dict(rows=rows,missing=[]))
    csvfile(out/"edge.csv",[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in rows],
            [k for k,v in rows[0].items() if not isinstance(v,(dict,list))])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--history",type=Path,required=True)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    main(a.out.resolve(),a.history.resolve(),a.verify)
