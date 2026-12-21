"""Read both complete ledgers and validate the original task, action and execution evidence."""
import argparse
from collections import Counter
from pathlib import Path

from return_study.records import put,sha,load,unpack,digest,require,encode
from return_study.diagnose import csvfile
from energy_compare import compare
from energy_plot import render
from timing_study.margins import summarize_mach


def provenance(home):
    roots=[home/"energy_v1",home/"reserve_v2"]
    metadata=[unpack((p/"protocol.json").read_bytes()) for p in roots]
    a,b=metadata
    for doc in metadata:
        require(digest(doc["spec"])==doc["identity"],"incorrect run identity")
    require(a["identity"]==b["spec"]["parent"] and b["spec"]["study"]==a["spec"]
            and a["spec"]["seconds"]==8 and not a["spec"]["training"],"unmatched protocols")
    rows=[]
    seals=[]
    for root,meta,n in zip(roots,metadata,[88,38],strict=True):
        data,seal=load(root/"ledger.json.gz",meta["identity"],"ledger")
        require(len(data["rows"])==n,"incomplete ledger")
        if root==roots[0]:
            require(digest(data["table"])==digest(compare(data["rows"])),"wrong primary summary")
        rows.extend(data["rows"])
        seals.append(seal)
    return metadata,rows,seals


def receipt(home,meta,case,row):
    a,b=meta
    arm,cid,panel=(row[k] for k in ("arm","case_id","panel"))
    require((cid,row["goal_km"],row["goal_mps"],row["scenario_id"],row["target_id"])==
            (case["case_id"],case["target"]["range_km"],case["target"]["speed_mps"],
             case["scenario_id"],case["target_id"]),"task mismatch")
    key=dict(case=digest(case),policy=a["spec"]["policy"])
    archive=arm=="base" and panel!="fresh"
    if archive:
        ref=a["spec"]["references"][cid]
        directory,i,name=ref["directory"],ref["study"],"parent"
        require(ref["panel"]==panel and ref["parent"]==row["receipt"],"wrong v12 parent")
    else:
        directory,i=("reserve_v2",b["identity"]) if arm=="bounded" else ("energy_v1",a["identity"])
        name=arm
        key.update(panel=panel,arm=arm)
    raw,sig=load(home/directory/"flights"/cid/(name+".json.gz"),i,key)
    r=raw["row"]
    require(sig==row["receipt"] and r["controller"]["policy_sha256"]==key["policy"] and
            r["target_range_km"]==row["goal_km"] and r["target_speed_mps"]==row["goal_mps"] and
            all(r[k]==row[k] for k in ("hit","failure_category","G","t_end","dD_km","dV_mps",
                                       "n_switches","V_end","range_km","min_margin")),"altered outcome")
    summary=summarize_mach(raw["transactions"],r["evidence_stats"])
    require(all(row[k]==v for k,v in summary.items()),"wrong Mach evidence")
    require(len(raw["transactions"])==len(raw["steps"])==len(raw["execution"]),"incomplete step record")
    for event,executed in zip(raw["transactions"],raw["execution"],strict=True):
        require(event["t"]==executed["t"] and event["CL_raw"]==executed["certified_cl"] and
                (event["mach"] is not None)==executed["committed"],"action mismatch")
    return raw


def headroom(raw):
    """Compare energy change relative to the same approximate upper speed envelope at 20 km."""
    m=raw.get("margins")
    if m is None:
        m=[dict(t=q["t"],**q["headroom"]) for q in raw["requests"]]
    v=raw["row"]["target_speed_mps"]-25.
    bound={q["t"]:q["speed_upper_slack_mps"]+v for q in m}
    charge=None
    if 408 in bound:
        charge=(bound[0]**2-bound[408]**2)/(bound[0]**2-v**2)
    return dict(first_negative_s=next((t for t,u in bound.items() if u<v),None),
                spent_408=charge,cap_408_mps=bound.get(408),
                full_brake_first_408=sum(q["requested_w"]==1 for q in raw["requests"][:34]),
                avg_w_first_408=sum(q["requested_w"] for q in raw["requests"][:34])/len(raw["requests"][:34]))


def diagnostic(raw,base,row):
    def choices(x):
        return [(p["committed"],p["certified_cl"],p["source"],p["target"],e["executed_CL_mean"])
                for p,e in zip(x["execution"],x["transactions"],strict=True)]
    def changed(a,b,dt):
        idx=next((j for j,(v,w) in enumerate(zip(a,b)) if v!=w),None)
        return idx*dt if idx is not None else (None if len(a)==len(b) else min(len(a),len(b))*dt)
    s=raw["row"]["evidence_stats"]
    delta=raw["row"]["G"]-base["row"]["G"]
    screen=raw.get("screen",[])
    q=raw["requests"]
    reqdiff=changed([r["action"] for r in q],[r["action"] for r in base["requests"]],12)
    exdiff=changed(choices(raw),choices(base),3)
    require(len(screen)==row["blocked"],"wrong number of blockers")
    if row["arm"]=="margin":
        require(not screen or exdiff is None or exdiff>=screen[0]["t"],"effect before margin trigger")
    return dict(panel=row["panel"],case_id=row["case_id"],arm=row["arm"],change_G=delta,
                first_request_diff_s=reqdiff,first_execution_diff_s=exdiff,
                first_screen_s=screen[0]["t"] if screen else None,
                height_blocks=sum(x.get("altitude",False) for x in screen),
                mach_blocks=sum(x.get("mach",True) for x in screen),blocked=row["blocked"],
                replacements=row["replacements"],height_min_m=s["minimum_margins"].get("altitude_lower",0)*10000
                if "altitude_lower" in s["minimum_margins"] else None,
                violated="|".join(raw["row"]["violated_constraints"]),
                reasons=encode(s["certification_reasons"]).decode(),**headroom(raw))


def report(home):
    meta,rows,seals=provenance(home)
    spec=meta[0]["spec"]
    cases={c["case_id"]:c for c in spec["cases"]}
    require(len(cases)==38 and set(cases)=={r["case_id"] for r in rows},"task count")
    dest=home/"energy_results"
    table=compare(rows)
    detail=[]
    for cid,c in cases.items():
        group=[r for r in rows if r["case_id"]==cid]
        expected=set(spec["arms"][spec["references"].get(cid,{}).get("panel","fresh")])|{"bounded"}
        require(len(group)==len(expected) and {x["arm"] for x in group}==expected,"bad task coverage")
        base=receipt(home,meta,c,next(x for x in group if x["arm"]=="base"))
        for row in group:
            x=base if row["arm"]=="base" else receipt(home,meta,c,row)
            detail.append(diagnostic(x,base,row))
    require(len({r["receipt"] for r in rows})==len(rows)==126,"duplicate results")
    for filename,objects in [("comparison",table),("diagnostics",detail),("all_flights",rows)]:
        csvfile(dest/(filename+".csv"),objects,list(dict.fromkeys(k for r in objects for k in r)))
    render(rows,dest)
    put(dest/"summary.json",encode(dict(identities=[d["identity"] for d in meta],ledgers=seals,
        report_files={p.name:sha(p.read_bytes()) for p in dest.iterdir() if p.suffix in (".csv",".png",".pdf")},
        source={k:sha(Path(__file__).with_name(k).read_bytes()) for k in
                ("energy_plot.py","energy_compare.py","energy_evidence.py")},pairs=table)))
    print(len(rows),"verified rows,",len(table),"separate comparisons")


if __name__=="__main__":
    tool=argparse.ArgumentParser()
    tool.add_argument("--home",type=Path,required=True)
    report(tool.parse_args().home.resolve())
