"""Read sealed receipts, independently recompute diagnostics, and export UTF-8 tables."""
from __future__ import annotations

import argparse
import csv
import io
from collections import Counter,defaultdict
from pathlib import Path

from .records import encode,digest,load,put,require,sha,unpack

LIMITS=("range_lower_slack_km","range_upper_slack_km","speed_upper_slack_mps")


def csvfile(path,rows,names):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=names,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    put(path,buf.getvalue().encode("utf-8-sig"))


def counts(rows):
    return dict(n=len(rows),baseline_hits=sum(x["hit"] for x in rows),
                measured=sum(x["n_windows"]>0 for x in rows),
                any_recovery=sum(x["rescue_observed"] is True for x in rows),
                any_lost=sum(x["loss_observed"] is True for x in rows),
                observed_conflict=sum(x["first_negative_s"] is not None for x in rows),
                cases_with_late_intervention=sum(x["already_negative"]>0 for x in rows),
                b1_match=sum(x["reference_scenes"]>0 for x in rows),
                observed_witness=sum(x["witness"] for x in rows),
                categories=dict(Counter(x["outcome"] for x in rows)))


def tabulate(spec,data):
    case_by_id={c["case_id"]:c for s in ("fit","holdout") for c in spec["cases"][s]}
    parents={p["case_id"]:p for p in data["parents"]}
    require(set(case_by_id)==set(parents) and len(parents)==len(data["parents"]), "bad parent set")
    groups=defaultdict(dict)
    for row in data["rows"]:
        k=(row["case_id"],row["t"])
        require(row["action"] not in groups[k],"duplicate intervention")
        groups[k][row["action"]]=row
    tasks,detail,unreached=[],[],[]
    for cid,p in sorted(parents.items()):
        info=case_by_id[cid]
        r=p["row"]
        flags=p["first_negative"]
        earliest=min((v for v in flags.values() if v is not None),default=None)
        entry=dict(split=p["split"],case_id=cid,scenario_id=p["scenario_id"],target_id=info["target_id"],
                   area=info["area"],b1_band=info["b1_band"],reference_scenes=info["reference_scenes"],
                   range_km=info["target"]["range_km"],speed_mps=info["target"]["speed_mps"])
        ticks=p["reached"]
        observed=[]
        for t in spec["times"]:
            if t not in ticks:
                unreached.append(dict(split=p["split"],case_id=cid,t=t,reason=r["failure_category"]))
                continue
            group=groups.pop((cid,t),{})
            require(set(group)==set(range(5)), "missing action group")
            base=group[0]
            require(base["hit"]==r["hit"] and base["G"]==r["G"],"replay mismatch")
            for index in range(5):
                x=group[index]
                require(x["parent_sha256"]==p["record_sha256"] and
                        x["effects"]["delta_return"]==x["G"]-base["G"],"incorrect pairing")
                if index:
                    observed.append(x)
                detail.append(dict(**entry,t=t,slot=index,level=x["level_index"],
                                   projected=x["projected"],first_preference=x["first_preference"],
                                   protected=x["guarded"],transition_locked=x["transition_locked"],
                                   **x["effects"],prior_conflict=earliest is not None and earliest<=t,
                                   base_G=base["G"],G=x["G"],base_hit=base["hit"],hit=x["hit"],
                                   category=x["failure_category"],min_margin=x["min_margin"],
                                   dD_km=x["dD_km"],dV_mps=x["dV_mps"],
                                   receipt=x["record_sha256"]))
        rescue=any(x["hit"] for x in observed) and not r["hit"]
        loss=any(not x["hit"] for x in observed) and r["hit"]
        tasks.append(dict(**entry,outcome=r["failure_category"],hit=r["hit"],G=r["G"],
                          dD_km=r["dD_km"],dV_mps=r["dV_mps"],first_negative_s=earliest,
                          **{k+"_first_s":flags[k] for k in LIMITS},
                          n_windows=len(ticks),already_negative=sum(earliest is not None and
                              earliest<=t for t in ticks),n_missing=len(spec["times"])-len(ticks),
                          n_alternatives=len(observed),witness=r["hit"] or rescue,
                          rescue_observed=rescue if observed else None,
                          loss_observed=loss if observed else None,
                          best_measured_G=max([r["G"]]+[x["G"] for x in observed]),
                          physical_failures=sum(x["failure_category"]=="PHYSICAL_CONSTRAINT_VIOLATION"
                                                for x in observed),
                          receipt=p["record_sha256"]))
    order=lambda x:(x["case_id"],x["t"])
    require(not groups and sorted(unreached,key=order)==sorted(data["unreached"],key=order),
            "unaccounted state")
    return tasks,detail


def diagnose(folder):
    study=unpack((folder/"study.json").read_bytes())
    identity=study["identity"]
    spec=study["spec"]
    require(identity==digest(spec),"damaged study")
    data,sig=load(folder/"labels.json.gz",identity,"labels")
    if (folder/"offline.json").exists():
        offline=unpack((folder/"offline.json").read_bytes())
        require(offline["labels"]==sig and offline["identity"]==identity,"wrong derived report")
    for row in data["parents"]+data["rows"]:
        label="parent" if row["role"]=="parent" else f't{row["t"]:04}_a{row["action"]}'
        path=folder/"rollouts"/row["split"]/row["case_id"]/(label+".json.gz")
        require(sha(path.read_bytes())==row["record_sha256"],"changed raw trajectory")
    tasks,detail=tabulate(spec,data)
    by={}
    for s in ("fit","holdout"):
        rows=[x for x in tasks if x["split"]==s]
        by[s]=dict(total=counts(rows))
        for field in ("area","b1_band","target_id","scenario_id"):
            by[s][field]={v:counts([x for x in rows if x[field]==v])
                          for v in sorted({x[field] for x in rows})}
    require(sum(x["n_windows"] for x in tasks)*5==len(detail),"mismatched actions")
    out=folder/"diagnostics"
    csvfile(out/"tasks.csv",tasks,list(tasks[0]))
    csvfile(out/"actions.csv",detail,list(detail[0]) if detail else ["case_id","t","slot"])
    info=dict(identity=identity,labels=sig,by=by,analysis=sha(Path(__file__).read_bytes()),
              fields=list(LIMITS),scope="observed alternatives only, one intervention per trajectory")
    put(out/"statistics.json",encode(info))
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    output=diagnose(parser.parse_args().folder)
    for role,group in output["by"].items():
        print(role,group["total"])
