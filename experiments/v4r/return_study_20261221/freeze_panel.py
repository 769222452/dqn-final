"""Write the prospective main panel without starting a single simulation."""
import argparse
from pathlib import Path
from collections import Counter

from run import HERE
from return_study.identity import design, TIMES, ACTORS, SOLVER, BASE
from return_study import cohorts
from return_study.diagnose import csvfile
from return_study.records import digest,sha,put,encode,require
from return_study.pipeline import plan


def freeze(dest):
    require(not dest.is_relative_to(HERE),"write outside the experiment")
    c=design("full")
    raw=cohorts.encode(c)
    require(sha(raw)==cohorts.FROZEN["full"],"drifted draw")
    put(dest/"panels.json",raw)
    rows=[]
    counts={}
    for s in ("fit","holdout","dev","gate"):
        group=c[s]
        counts[s]=dict(n=len(group),n_scenarios=len({x["scenario_id"] for x in group}),
                       area=dict(Counter(x["area"] for x in group)),
                       non_M=dict(Counter(x["area"]+x["b1_band"] for x in group if x["area"]!="M")))
        for case in group:
            rows.append(dict(split=s,case_id=case["case_id"],scenario=case["scenario_id"],
                             target=case["target_id"],range_km=case["target"]["range_km"],
                             speed_mps=case["target"]["speed_mps"],
                             area=case["area"],band=case["b1_band"],
                             historical_matches=case["reference_scenes"]))
    csvfile(dest/"panels.csv",rows,list(rows[0]))
    put(dest/"design.json",encode(dict(schema="V4R return panel v1",solver=SOLVER,base=BASE,
        primary_weights=dict(M=.5,F=.3,X=.2),actors=ACTORS,counts=counts,
        scope="design only; no final test",panel_sha256=sha(raw),panel_csv_sha256=sha(
            (dest/"panels.csv").read_bytes()),times=TIMES["full"],evaluation=plan())))
    return counts


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    print(freeze(parser.parse_args().dest.resolve()))
