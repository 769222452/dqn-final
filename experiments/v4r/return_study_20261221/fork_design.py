"""Freeze two difficult targets from V3, but four disjoint development fields."""
from pathlib import Path
import sys
import run
from return_study import cohorts as co
from return_study.records import require,digest,put,encode,unpack
from return_study.identity import ACTORS,SOLVER
from predict_run import check_spec
from fork_control import TIMES,ARMS

FIRST=43_960_000


def freeze(home):
    ref=check_spec(unpack((home/"predict_ops/design.json").read_bytes()))
    blocked,_,bins=co._archive()
    protected=[*co.CFG["v4r"]["splits"].values(),co.P["test_scenario_range"],
               *co.paired_design.TRAIN.values(),co.paired_design.DEV,(1000000,1200399),
               *(v for k,v in co.CFG["seeds"].items() if k!="training_runs")]
    require(all(FIRST+3<a or b<FIRST for a,b in protected),"protected range")
    for size in ("full","smoke"):
        for group in co.make(size).values():
            blocked.update(c["scenario"]["seed"] for c in group)
    blocked.update(z["case"]["scenario"]["seed"] for z in ref["tasks"])
    prev=unpack((home/"energy_v1/protocol.json").read_bytes())
    require(digest(prev["spec"])==prev["identity"]==ref["reference"],"old identity")
    blocked.update(z["scenario"]["seed"] for z in prev["spec"]["cases"])
    slots=ref["slots"][:2]
    rows=[]
    for seed in range(FIRST,FIRST+4):
        require(seed not in blocked,"field used")
        for j,t in enumerate(slots):
            c=co._case("fork",seed,j,t)
            c["target_id"]=c["target"]["name"]="fork_goal_"+str(j)
            rows.append(c)
    return dict(schema="certified-actions-1",reference=digest(ref),policy=ACTORS["v12"],
        solver=SOLVER,seconds=8,times=TIMES,arms=ARMS,source_goals=slots,cases=rows,
        workers=48,official_test=False,training=False,first=FIRST,fields=4,
        primary="within-state G and hit pairs against unmodified V3; all and long-forecast interruption strata",
        grouping="keep all attempts; exact post hoc execution clusters do not change denominators")


if __name__=="__main__":
    h=Path(sys.argv[1])
    spec=freeze(h)
    put(h/"fork_ops/design.json",encode(spec))
    print(digest(spec),spec["source_goals"])
