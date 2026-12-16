"""Describe prior data support. Never transfer a counterfactual effect between visits."""
from collections import Counter, defaultdict
import csv
import gzip

from experiments.v4r.teacher_pairs32_20261216.protocol import check
from .stats import counts, mean


def history_matches(pre,rows):
    train=Counter()
    held=Counter()
    observations=Counter()
    with gzip.open(pre/"label_audit.csv.gz","rt",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["disposition"]=="excluded":
                continue
            prefix=(r["case"],r["role"],r["observation_sha"])
            key=(*prefix,r["target_sha"])
            if r["disposition"]=="fit":
                train[key]+=1
                observations[prefix]+=1
            else:
                held[key]+=1
    for r in rows:
        role="correction" if r["index"] else "initial"
        prefix=(r["case"],role,r["obs_sha"])
        key=(*prefix,r["target_sha"])
        r.update(fit_same_input=observations[prefix],fit_same_input_target=train[key],
                 holdout_same_input_target=held[key])
        check(not (r["fold"]!="fit" and r["fit_same_input"]), "split leakage")


def cases_table(rows,groups):
    by=defaultdict(list)
    for x in rows:
        by[x["case"]].append(x)
    result=[]
    for k,g in sorted(groups.items()):
        items=by[k]
        check(items and items[0]["index"]==0,"no initial observation")
        measured=[x for x in items if x["evaluated"]]
        changes=[x for x in items[1:] if x["status"]=="ACCEPTED_IMPROVEMENT"]
        q={key:items[0][key] for key in ("case","scenario","stratum","fold","hard","panel",
                                         "baseline_outcome","baseline_G")}
        q.update(r0_teacher=g["teacher_outcome"],group117=g["group117"]=="True",
                 historical_hits=int(g["history_hits"]),visits=len(items),
                 initial_fit_matches=items[0]["fit_same_input_target"],
                 opening_nrmse=items[0]["norm_rmse"],
                 eligible=sum(x["eligible"] for x in items),accepted_corrections=len(changes),
                 matched_corrections=sum(x["fit_same_input_target"]>0 for x in changes),
                 mean_correction_nrmse=mean([x["norm_rmse"] for x in changes]),
                 evaluated=len(measured),not_evaluated=len(items)-len(measured))
        for role in ("initial","correction"):
            sub=[x for x in measured if (x["index"]==0)==(role=="initial")]
            check(len(sub)<=1,"multiple local counterfactuals at same slot")
            for field in ("different_execution","delta_G","alternative_outcome"):
                q[role+"_"+field]=sub[0][field] if sub else None
        result.append(q)
    return result


def group_stats(items):
    check(len(items)==800,"denominator")
    out={}
    for label,xs in [("all",items),("hard128",[x for x in items if x["hard"]]),
                     ("hard14",[x for x in items if x["hard"] and x["panel"]]),
                     ("rest114",[x for x in items if x["hard"] and not x["panel"]]),
                     ("old117",[x for x in items if x["group117"]])]:
        fit=[x for x in xs if x["fold"]=="fit"]
        out[label]=dict(n=len(xs),fit=len(fit),r0_teacher=counts(x["r0_teacher"] for x in xs),
                        r9_student=counts(x["baseline_outcome"] for x in xs),
                        local_pairs=sum(x["evaluated"] for x in xs),
                        cases_paired=sum(x["evaluated"]>0 for x in xs),
                        historical_fit_same_initial=sum(x["initial_fit_matches"]>0 for x in fit),
                        historical_fit_same_corrections=sum(x["matched_corrections"] for x in fit),
                        n_fit_changes=sum(x["accepted_corrections"] for x in fit),
                        corrections_available=sum(x["accepted_corrections"]>0 for x in xs),
                        cases_any_evaluated_rescue=sum(any(
                            x[r+"_alternative_outcome"]=="COMPLETED_HIT" and
                            x["baseline_outcome"]!="COMPLETED_HIT" for r in ("initial","correction")
                            ) for x in xs))
    return out
