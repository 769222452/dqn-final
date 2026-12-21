"""Freeze the diagnostic replay and novel L2 cross before any comparison."""
import run
from pathlib import Path
from collections import Counter
from return_study import cohorts as co
from return_study.records import digest,encode,put,require,unpack
from return_study.identity import ACTORS,SOLVER

FIRST=43_940_000
BANDS=(("M",1800,1970,1050,1070),("M",1800,1970,1075,1130),
       ("F",2000,2200,1200,1375),("M",2200,2370,1400,1625))
HISTORY={"fit":["42900008_3","42900009_3"],
         "low":[f"4390000{w}_{j}" for w in (1,2,3) for j in (0,1)],
         "edge":[f"4391000{w}_0" for w in range(4)]}


def freeze(home):
    src=unpack((home/"energy_v1/protocol.json").read_bytes())
    s=src["spec"]
    require(digest(s)==src["identity"] and s["policy"]==ACTORS["v12"] and len(s["cases"])==38,"source")
    blocked,seen,bins=co._archive()
    protected=[*co.CFG["v4r"]["splits"].values(),co.P["test_scenario_range"],
               *co.paired_design.TRAIN.values(),co.paired_design.DEV,(1000000,1200399),
               *(v for k,v in co.CFG["seeds"].items() if k!="training_runs")]
    require(all(FIRST+11<a or b<FIRST for a,b in protected),"overlap with protected data")
    for c in s["cases"]+[x for size in ("full","smoke") for g in co.make(size).values() for x in g]:
        seen.add((c["target"]["range_km"],c["target"]["speed_mps"]))
        blocked.add(c["scenario"]["seed"])
    slots=[]
    pool=co.paired_design._draw(co.CFG,FIRST)
    for label,x1,x2,y1,y2 in BANDS:
        x,y=next((x,y) for x,y in pool[label] if x1<=x<x2 and y1<=y<y2 and (x,y) not in seen)
        slots.append((x,y,label,*co._support(x,y,bins)))
        seen.add((x,y))
    rows=[]
    for g,tails in HISTORY.items():
        for tail in tails:
            matches=[c for c in s["cases"] if c["case_id"].endswith("_"+tail)]
            require(len(matches)==1 and s["references"][matches[0]["case_id"]]["panel"]==g,"history")
            rows.append(dict(panel=g,case=matches[0]))
    for seed in range(FIRST,FIRST+12):
        require(seed not in blocked,"weather used")
        for i,t in enumerate(slots):
            c=co._case("blind",seed,i,t)
            c["target_id"]=c["target"]["name"]=f"blind_goal_{i}"
            rows.append(dict(panel="blind",case=c))
    require(Counter(z["panel"] for z in rows)==dict(fit=2,low=6,edge=4,blind=48),"denominator")
    return dict(schema="joint-check-v3",tasks=rows,arms=["base","bounded","predict"],
        reference=src["identity"],solver=SOLVER,policy=ACTORS["v12"],seconds=8,training=False,
        official_test=False,slots=slots,bands=BANDS,fields=12,first=FIRST,
        primary="paired blind hit differences, predict-base and predict-bounded; no adoption",
        historical="diagnostics only; no pooling",resample_unit="whole L2 field",
        workers=48,allow_reweighting=False)


if __name__=="__main__":
    import sys
    p=Path(sys.argv[1])
    spec=freeze(p)
    put(p/"predict_ops"/"design.json",encode(spec))
    print(digest(spec),spec["slots"])
