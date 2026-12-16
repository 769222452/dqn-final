"""Manifest and contrast definitions for the preselected 24 training pairs."""
import csv
from collections import Counter
from pathlib import Path

from experiments.v4r.teacher_pairs32_20261216.protocol import check, sha, dump

POLICY="d3f77fc00ae8c1613e7de36d4d6f068b9c31380072c14b1e4203695a4deff040"
FILE="327f0ed30dc4e48ac077e58e56fc3a88351a6a094060946b154a4edc4d8522fb"
INDEX="52aea6f4121f9c71d32a75237dad07a781b8871a19e8ce6e4eab5a154d5eec76"
BIND="aff40d34c5886ef1655067f26cb2a27636a42beacf8b953e948a2f744ce17896"
ORIGINAL="c00645aaee7a3bb51bcc41a42d0d390f08fea94f"
SOURCE="ce9b98f8796396622d75f8ebaaaa1d35577384ab"
FILES={"pairs24.csv":"613fc0148a6ff36217d0d473175ef14356b4c4a265eb3afedab0c02e1b63f168",
       "planned96_not_run.csv":"8dd4288474b6302222a85c2d466ac75c198a294b558e067f4269d0bb4941d90b"}
SPEC=dict(seed=17,policy=POLICY,model_file=FILE,round8_index=INDEX,binding=BIND,
          original=ORIGINAL,base=SOURCE,manifests=FILES,cohort="fit_only",frozen=True,
          update=False,test=False,full_scenario=True,arm="morph",solver="unaltered",
          slots=["HH","CC","HC","CH"],first_letter="target",second_letter="scenario",
          H="history_unresolved",C="matched_control",
          contrasts={"00":"both_crosses_missed","01":"target_pattern","10":"scene_pattern",
                     "11":"both_crosses_hit"}, exclude_drift_from_attribution=True,
          operation="full_chain_relabel",sample="24 preselected pairs, not an accuracy test")


def locked():
    result=[]
    for name,digest in FILES.items():
        data=(Path(__file__).parent/name).read_bytes()
        check(sha(data)==digest,"unrecognized study plan")
        result.append(list(csv.DictReader(data.decode("utf-8-sig").splitlines())))
    return result


def schedule(pairs,plan,cases,held):
    check(len(pairs)==24 and len(plan)==96,"denominator")
    check(Counter((p["stratum"],p["diagnostic_bin"]) for p in pairs)==
          Counter({(s,b):6 for s in "FM" for b in ("near","far")}),"cell balance")
    result={}
    seen=set()
    for i,p in enumerate(pairs):
        n=p["pair"]
        check(n==f"P{i+1:02d}","pair order")
        ids={"H":p["case"],"C":p["reference"]}
        for arm,col in (("H","scenario"),("C","other_scenario")):
            k=ids[arm]
            c=cases[k]
            check(k==c["case_id"] and k[-1]==p["stratum"] and k[:-2] not in held and
                  c["scenario_id"]==p[col] and p[col] not in seen and
                  c["scenario_id"]=="L2_"+str(c["scenario"]["seed"]) and
                  c["scenario"]["level"]=="L2","case mismatch, repetition or holdout")
            seen.add(p[col])
        for j,slot in enumerate(SPEC["slots"]):
            u,v=ids[slot[0]],ids[slot[1]]
            orig=u==v
            key=n+"_"+slot
            planned=plan[i*4+j]
            status="COMPLETED_MISS" if slot=="HH" else "COMPLETED_HIT" if slot=="CC" else ""
            check(planned==dict(pair=n,target_case=u,scenario_case=v,scenario_id=cases[v]["scenario_id"],
                  policy="V8",role="replay" if orig else "cross",old_status=status,new_status="NOT_RUN"),
                  "not the original schedule")
            case=dict(cases[u],scenario=cases[v]["scenario"],scenario_id=cases[v]["scenario_id"])
            if not orig:
                case["case_id"]=f"v8_{key}_{u[-1]}"
            result[key]=dict(slot=slot,pair=n,case=case,inputs=planned,case_sha=sha(dump(case)))
    check(len(seen)==48 and len(result)==96 and len({r['case_sha'] for r in result.values()})==96,
          "incomplete or duplicate design")
    return result


def classify(hc,ch,reproduced):
    check(all(type(x) is bool for x in (hc,ch,reproduced)),"strict outcomes")
    if not reproduced:
        return "replay_drift"
    return SPEC["contrasts"][str(int(hc))+str(int(ch))]


def verify_ledger(data,tasks):
    check(len(data)==len(tasks)==96 and {r["key"] for r in data}==set(tasks),
          "duplicate or missing records")
    for r in data:
        x=tasks[r["key"]]
        check(x["case_sha"]==r["case_sha"] and x["slot"]==r["slot"] and x["pair"]==r["pair"],
              "outcome attached to wrong case")
