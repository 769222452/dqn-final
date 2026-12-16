"""Independent post-run checks. Use only training records and the new diagnostic trial."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace
import zipfile

from experiments.v4r.teacher_pairs32_20261216 import audit as prior
from experiments.v4r.teacher_pairs32_20261216.analysis import validate_endpoint
from experiments.v4r.teacher_pairs32_20261216.protocol import (
    POLICY, CONFIG, PANEL_FILE, POLICY_FILE, INDEX, check, compare_baseline, dump, read, sha)
from experiments.v4r.teacher_pairs32_20261216.support import R9
from .design import SPEC, compare_prefix, verify_returns, queue, make_cases
from .stats import grid_stats, interaction, label_summary, panel_stats

PRIOR_DIGEST = "d84f72c0c3de10b00874dfc4d279646326227ec234e8e4b3c845b764db343a51"
REFERENCE = "bb56e46904168b2c7eb9188ffa9f77585544ddbf36245b9354b886f6391ec7e2"
SNAPSHOT = "c19b29e4221213644bb5b4d6c6f9ac24bd2f5f287027c77158167052c77cfc44"
FLIGHT = ("hit","G","failure_category","dD_km","dV_mps","t_end","range_km","V_end",
          "min_margin","n_switches","wall_s","reason")


def csvout(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,columns)
        writer.writeheader()
        writer.writerows(rows)


def save(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def prev_evidence(pre,folder):
    meta=read(pre/"complete.json",PRIOR_DIGEST)
    check(meta["test_access"] is False,"previous test access")
    src=pre/"training_cases.csv"
    check(sha(src.read_bytes())==meta["artifacts"][src.name],"wrong training cases")
    with src.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    groups={x["case"]:x for x in rows}
    check(len(groups)==len(rows)==800 and sum(x["group128"]=="True" for x in rows)==128,
          "incorrect historical denominator")
    labels=pre/"label_audit.csv.gz"
    check(sha(labels.read_bytes())==meta["artifacts"][labels.name],"historical qualification changed")
    visits=Counter()
    totals=Counter()
    with gzip.open(labels,"rt",encoding="utf-8-sig") as f:
        for x in csv.DictReader(f):
            k,r=x["case"],int(x["collection"])
            check(k in groups and 0<=r<9 and x["fold"]==groups[k]["fold"] and
                  int(x["visit_index"])==visits[k,r],"historical visit order or split")
            visits[k,r]+=1
            eligible=x["status"] in ("ACCEPTED_IMPROVEMENT","FEASIBLE_HOLD")
            check(x["disposition"]==(x["fold"] if eligible else "excluded"),"qualification drift")
            totals[r,x["role"],x["status"],x["disposition"]]+=1
    check(len(visits)==7200,"missing case-collection")
    previous=prior.evaluate(folder/"verified/results",folder/"reference.json.gz",pre)
    check(previous["status_counts"]==dict(MATCHED=58,NO_QUALIFIED_CHANGE=6),"prior replay drift")
    ref=prior.unzip(folder/"reference.json.gz",REFERENCE)
    old=prior.unzip(folder/"rows9.json.gz",R9)
    check(set(old)==set(groups),"prior R9 keys")
    chart=[dict(round=r,role=a,status=s,disposition=d,count=n)
           for (r,a,s,d),n in sorted(totals.items())]
    return groups,ref,old,previous,chart


def join_labels(records,groups,ref,old,previous,hist):
    """Join only one-time substitutions. A full TT flight never provides single-label credit."""
    check(set(records)==set(groups)==set(old)==set(hist),"missing or unknown label case")
    matched={(r["case"],int(r["t"]//48)):r for r in previous["rows"] if r["valid"]}
    check(len(matched)==58,"repeated pairs")
    out=[]
    for k,v in sorted(records.items()):
        x=groups[k]
        check(v["source"]==hist[k] and v["scenario"]==x["scenario"] and
              v["fold"]==("fit" if x["fold"]=="fit" else "internal_holdout"),"mixed label archive")
        ok={r["index"]:r for r in old[k]}
        check(len(ok)==len(old[k]) and 0 in ok,"bad legacy corrections")
        for j,r in enumerate(v["labels"]):
            check(j==r["index"] and r["t_s"]==j*48 and math.isfinite(r["norm_rmse"]) and
                  r["eligible"]==(r["status"] in ("ACCEPTED_IMPROVEMENT","FEASIBLE_HOLD")),
                  "invalid label")
            expected=r["eligible"] and (j==0 or r["status"]=="ACCEPTED_IMPROVEMENT")
            check((j in ok)==expected,"qualified changes differ from old ledger")
            if expected:
                z=ok.pop(j)
                check(math.isclose(r["norm_rmse"]**2,z["sq"],rel_tol=1.e-10,abs_tol=1.e-14)
                      and z["clipped"]==r["clipped"] and z["eq"]==r["student_equals_target"],
                      "student plan residual drift")
            item=dict(case=k,scenario=x["scenario"],stratum=x["stratum"],fold=x["fold"],
                      hard=x["group128"]=="True",panel=k in ref,origin="R9",**r,
                      evaluated=False,evidence_status="UNEVALUATED",different_request=None,
                      different_execution=None,timing=None,first_diff_s=None,baseline_outcome=v["outcome"],
                      alternative_outcome=None,baseline_G=v["G"],alternative_G=None,delta_G=None,
                      sign=None,rescued=None,lost=None,identical_states=None)
            if (k,j) in matched:
                pair=matched.pop((k,j))
                pos=ref[k]["positions"][str(j)]
                check(r["obs_sha"]==pos["obs_hash"] and r["status"]==pos["label"] and
                      all(r[a+"_sha"]==sha(dump(pos[a])) for a in ("raw","student","target")) and
                      pair["student"]["G"]==v["G"] and pair["student"]["failure_category"]==v["outcome"]
                      and pair["t"]==r["t_s"],"pair visit, action or outcome mismatch")
                q=pair["teacher_vs_student"]
                item.update(evaluated=True,evidence_status="ONE_SUBSTITUTION_STUDENT_FOLLOWUP",
                            different_request=not q["same_request"], different_execution=not q["same_execution"],
                            timing=q["timing"],first_diff_s=q["diff_s"],identical_states=q["same_states"],
                            alternative_outcome=pair["teacher"]["failure_category"],alternative_G=pair["teacher"]["G"],
                            delta_G=q["delta_G"],sign=q["sign"],rescued=q["rescued"],lost=q["lost"])
                for field in ("dD_km","dV_mps","min_margin","t_end"):
                    for actor in ("student","teacher"):
                        item[actor+"_"+field]=pair[actor][field]
            out.append(item)
        check(not ok,"missing corrections")
    check(not matched,"unmatched return pairs")
    return out


def label_stats(rows):
    groups={"all":rows,"hard128":[x for x in rows if x["hard"]],
            "panel32":[x for x in rows if x["panel"]],"initial":[x for x in rows if not x["index"]],
            "correction":[x for x in rows if x["index"]],"qualified_changes":[x for x in rows
                     if x["index"] and x["status"]=="ACCEPTED_IMPROVEMENT"],
            "eligible":[x for x in rows if x["eligible"]]}
    for name,cond in [("clipped",lambda x:x["clipped"]),("unclipped",lambda x:not x["clipped"]),
                      ("hard14",lambda x:x["hard"] and x["panel"])]:
        groups[name+"_corrections"]=[x for x in groups["correction"] if cond(x)]
        if name=="hard14":
            groups["hard14_initial"]=[x for x in groups["initial"] if cond(x)]
    return {k:label_summary(v) for k,v in groups.items()}


def old_records(snapshot, panel, m):
    result={}
    with zipfile.ZipFile(snapshot) as z:
        checksum=z.read("SHA256SUMS")
        check(sha(checksum)==SNAPSHOT,"teacher snapshot")
        h={name:v for v,name in (x.split("  ",1) for x in checksum.decode().splitlines())}
        root="results/morph/round_00/"
        hist=m["historical"]["TT"]
        check(hist["index_sha"]==h[root+"index.json"],"R0 index")
        for k in panel:
            path=root+"records/"+k+".json.gz"
            raw=z.read(path)
            check(sha(raw)==h[path]==hist["records"][k],"R0 file digest")
            obj=json.loads(gzip.decompress(raw))
            d=obj["data"]
            check(sha(dump(d))==obj["sha256"] and d["batch"]==hist["binding"] and
                  d["case_sha256"]==sha(dump(m["cases"][k])) and
                  d["row"]["controller"]["teacher_sha256"]==m["teacher_sha"],"wrong R0")
            result[k]=d
    return result


def new_records(root,pre,pairs,idx_digest,source):
    from .run import OLD_INDEX,OLD_MANIFEST,R0_INDEX
    from experiments.v4r.paired_admission_20261216 import actors as a
    from experiments.v4r.paired_admission_20261216.contract import CFG
    m=read(root/"manifest.json")
    ix=read(root/"index.json",idx_digest)
    f=m["frozen"]
    check(m["id"]==ix["id"]==sha(dump({k:v for k,v in m.items() if k!="id"})) and
          m["spec"]==json.loads(dump(SPEC)) and f["source"]==source and
          sha(dump(CFG))==sha(dump(f["config"]))==CONFIG and f["policy_file"]==POLICY_FILE and
          m["previous_index"]==OLD_INDEX and m["previous_manifest"]==OLD_MANIFEST and
          m["historical"]["TT"]["index_sha"]==R0_INDEX and m["historical"]["ST"]["index_sha"]==INDEX,
          "experiment identity")
    old=read(pairs/"verified/results/manifest.json",OLD_MANIFEST)
    oldidx=read(pairs/"verified/results/index.json",OLD_INDEX)
    check(old["id"]==oldidx["id"]==m["prior_run"] and old["physical"]==f["physical"]
          and old["inputs"]==f["inputs"],"mismatched experiment")
    check(all(sha((Path(__file__).parent/k).read_bytes())==v for k,v in m["code"].items()),
          "simulation code changed")
    panel=read(pre/"audit_panel.json",PANEL_FILE)
    grid=make_cases(CFG,[])
    todo=queue(panel["rows"],grid)
    check(sha(dump(grid))==m["grid_sha"] and all(m["cases"][c["case_id"]]==c for c in grid)
          and panel==f["panel"] and [list(t) for t in todo]==m["queue"],"changed grid or panel")
    verify_returns(ix["rows"],todo)
    keys={k for _,k,_ in todo}
    check(keys==set(m["cases"]) and {p.name for p in root.glob("*.json.gz")}==
          {f"{k}_{arm}.json.gz" for _,k,arm in todo}|{"labels.json.gz"},"unexpected result files")
    results={k:{} for k in keys}
    for r in ix["rows"]:
        k,arm=r["key"],r["arm"]
        case=m["cases"][k]
        obj=prior.unzip(root/f"{k}_{arm}.json.gz",r["sha256"])
        d=obj["data"]
        row=d["row"]
        check(obj["receipt"]=={x:y for x,y in r.items() if x!="sha256"} and
              r["case_sha256"]==sha(dump(case)) and r["experiment"]==m["id"] and
              row["case_id"]==k and row["hit"]==r["hit"] and row["G"]==r["G"] and
              row["failure_category"]==r["outcome"],"return receipt")
        validate_endpoint(row)
        a.audit.check_row(row,case,CFG,*a.audit.validate_paired_config(CFG))
        a._check_requests(d,True)
        check(d["start_index"]==1262 and sha(dump(d["certified_cl_values"]))==
              "b584ee286ee0b91b5bbf24de922cc2977ae7733614f0e78a051875d80e92d8f0",
              "start index or certified action table differs from independent R0 archive")
        a._check_steps(d,True,SimpleNamespace(start=1262,db=SimpleNamespace(ids=range(2091)),
                                               cl_actions=d["certified_cl_values"]))
        ctrl=row["controller"]
        check(ctrl["teacher_sha256"]==m["teacher_sha"] and ctrl["morph"] is True and
              ctrl.get("policy_sha256")== (None if arm=="TT" else POLICY) and
              ctrl["cycles"]==len(d["labels"])==len(d["plans"])==(len(d["steps"])+15)//16
              and (ctrl.get("schedule")=="ST")== (arm=="ST"),"actor contract")
        if arm in ("TT","ST"):
            i=int(arm=="ST")
            check(all(d["plans"][j][1]==d["labels"][j][1] for j in range(i,len(d["plans"]))),
                  "teacher action contract")
        results[k][arm]=obj
    archive=prior.unzip(root/"labels.json.gz",ix["labels"])
    check(archive["id"]==m["id"],"wrong historical label run")
    return m,ix,results,archive["records"]


def first_period(record,leg):
    diff=[key for key,n in (("plans",1),("requests",4),("execution",16)) if record[key][:n]!=leg[key][:n]]
    states=[]
    for i in range(0,min(16,len(record["steps"])),4):
        e=record["steps"][min(i+3,len(record["steps"])-1)]
        states.append([e[1],*e[2:6],e[10],e[12]])
    if states!=leg["states"][:4]:
        diff.append("states")
    return diff


def combine(m,results,groups,previous,pairs,snapshot):
    from experiments.v4r.teacher_pairs32_20261216.analysis import actual
    trial={p["case"]:p for p in previous["rows"] if p["slot"]=="initial"}
    old=old_records(snapshot,trial,m)
    panel,grid=[],[]
    for k,arms in sorted(results.items()):
        c=m["cases"][k]
        p=dict(case=k,scenario=c["scenario_id"],stratum=k[-1],target=c["target_id"],
               environment=c["scenario"]["seed"],range_target=c["target"]["range_km"],
               speed_target=c["target"]["speed_mps"])
        for arm,d in arms.items():
            p[arm]=d["data"]["row"]
        tt=arms["TT"]["data"]
        if k not in trial:
            ss=arms["SS"]["data"]
            check(ss["labels"][0][0]==tt["labels"][0][0],"different opening observation in grid")
            p.update(same_shadow_teacher=ss["labels"][0][:4]==tt["labels"][0][:4],
                     same_first_plan=ss["plans"][0]==tt["plans"][0],
                     same_first_execution=actual(ss)[:16]==actual(tt)[:16])
            grid.append(p)
            continue
        check(trial[k]["valid"] and trial[k]["scenario"]==p["scenario"],"historical pairing mismatch")
        st=arms["ST"]["data"]
        a=arms["ST"]["receipt"]
        original=old[k]
        drift=compare_baseline(tt,original,0)
        if tt["steps"]!=original["steps"]:
            drift.append("steps")
        check(drift==arms["TT"]["receipt"]["historical_difference"] and
              compare_prefix(tt,original)==arms["TT"]["receipt"]["prefix_difference"],"wrong TT audit")
        prefix=[]
        for code,actor,current in [("SS","student",st),("TS","teacher",tt)]:
            leg=prior.unzip(pairs/"verified/results"/k/("initial_"+actor+".json.gz"))
            check(leg["experiment"]==m["prior_run"] and leg["case"]==k and leg["policy"]==POLICY,
                  "wrong previous opening")
            p[code]=leg["row"]
            prefix.extend(code+":"+x for x in first_period(current,leg))
            check(all(p[code][f]==trial[k][actor][f] for f in FLIGHT),"wrong historical row")
        if st["labels"][0][:4]!=tt["labels"][0][:4] or not a["opening_label_match"]:
            prefix.append("opening_label")
        if a["prefix_difference"]:
            prefix.append("R9")
        if not m["versions_equal"]:
            prefix.append("runtime_versions")
        if len(st["labels"])>1:
            check(st["labels"][1][0][-6:]==st["plans"][0][1],"memory mismatch")
        check(p["scenario"]==groups[k]["scenario"] and groups[k]["fold"]=="fit","wrong panel split")
        p.update(hard=groups[k]["group128"]=="True",sample=trial[k]["group"],
                 historical_TT=original["row"],historical_difference=",".join(drift),
                 prefix_difference=",".join(prefix), comparable=not prefix,
                 handoff_reached=st["row"]["controller"]["handoff_reached"])
        p["interaction_G"]=interaction(p) if p["comparable"] else None
        panel.append(p)
    check(len(panel)==32 and sum(r["hard"] for r in panel)==14 and len(grid)==64,"wrong denominator")
    return panel,grid


def flat(pairs):
    output=[]
    for p in pairs:
        row={k:v for k,v in p.items() if not isinstance(v,dict)}
        for k,r in p.items():
            if isinstance(r,dict):
                row.update({k+"_"+field:r[field] for field in FLIGHT})
        for y,x in [("TT","SS"),("TS","SS"),("TT","ST"),("ST","SS"),("TT","TS")]:
            if x in p and y in p:
                row[f"{y}_minus_{x}_G"]=p[y]["G"]-p[x]["G"] if p.get("comparable",True) else None
        output.append(row)
    return output


def run(arg):
    m,ix,results,records=new_records(arg.root,arg.prior,arg.pairs,arg.index,arg.source)
    groups,ref,old,previous,chart=prev_evidence(arg.prior,arg.pairs)
    labels=join_labels(records,groups,ref,old,previous,m["historical"]["ST"]["records"])
    from .lineage import history_matches,cases_table,group_stats
    history_matches(arg.prior,labels)
    cases=cases_table(labels,groups)
    panel,grid=combine(m,results,groups,previous,arg.pairs,arg.snapshot)
    from .distribution import distribution
    footprint,coords=distribution(m["frozen"]["config"],groups,grid)
    for c in cases:
        c.update(coords[c["case"]])
    out=arg.out
    data=dict(distribution=footprint,experiment=m["id"],index=arg.index,source=arg.source,physical=m["frozen"]["physical"],
              config=CONFIG,policy=POLICY,teacher=m["teacher_sha"],grid_sha=m["grid_sha"],
              previous=m["prior_run"], elapsed_s=ix["wall_s"], versions_equal=m["versions_equal"],
              cases=len(results),flights=len(ix["rows"]),grid=grid_stats(grid),panel=panel_stats(panel),
              labels=label_stats(labels),cohorts=group_stats(cases),status_counts=previous["status_counts"],
              unpaired=[x["case"] for x in previous["rows"] if not x["valid"]],
              previous_count=sum(r["count"] for r in chart),
              previous_disposition={s:sum(r["count"] for r in chart if r["disposition"]==s)
                                    for s in ("fit","holdout","excluded")})
    out.mkdir(exist_ok=False)
    csvout(out/"training_rounds_0_to_8.csv",chart)
    csvout(out/"training_R9_visits.csv",labels)
    csvout(out/"training_800.csv",cases)
    csvout(out/"paired_32.csv",flat(panel))
    csvout(out/"crossed_64.csv",flat(grid))
    csvout(out/"trial_192.csv",ix["rows"])
    save(out/"diagnostic.json",data)
    save(out/"previous_64_slots.json",previous)
    save(out/"design.json",dict(id=m["id"],grid_sha=m["grid_sha"],spec=m["spec"],cases=m["cases"],
                                hashes={k:v["index_sha"] for k,v in m["historical"].items()}))
    print("AUDITED",data["experiment"],len(ix["rows"]),len(labels),len(panel),len(grid))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("root","prior","pairs","snapshot","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--index",required=True)
    parser.add_argument("--source",required=True)
    run(parser.parse_args())
