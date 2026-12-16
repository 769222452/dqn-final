"""Only original-condition runs can supply a witness for an original task."""
from collections import Counter
from experiments.v4r.paired_outcome_study.cohorts import diagnose
from experiments.v4r.teacher_pairs32_20261216.protocol import check
from experiments.v4r.v8_pairs96_20261216.history import HIT,MISS


def reachability(a,coverage,records):
    hard={r["case"]:r for r in diagnose(a)["rows"] if r["group128"]}
    sample={q["case"]:q for q in coverage if q["arm"]=="H"}
    check(len(hard)==128 and len(sample)==24 and sample.keys()<=hard.keys(),"wrong population")
    output=[]
    for k,row in sorted(hard.items()):
        teacher=a.m[0][k][1]==HIT
        fixed=[j for j,r in enumerate(a.f) if r[k][1]==HIT]
        status="morph_witness" if teacher else "fixed_only" if fixed else "unresolved"
        sub=sample.get(k)
        check(not sub or status=="unresolved","unexpected reference in panel")
        original=[r[k] for r in a.m+a.f]
        completed=[r for r in original if r[1] in (HIT,MISS)]
        repeated=[records[f"V{v}_"+k]["row"] for v in (8,9) if f"V{v}_"+k in records]
        output.append(dict(case=k,scenario=row["scenario"],stratum=k[-1],fold=row["fold"],
            original_evidence=status,teacher_hit=teacher,fixed_success_rounds=" ".join(str(j) for j in fixed),
            original_completed=len(completed),original_hit_count=sum(r[1]==HIT for r in original),
            best_joint_ratio=min((max(abs(r[3])/5,abs(r[4])/25) for r in completed),default=None),
            original_replayed=len(repeated),original_replay_hit=sum(r["hit"] for r in repeated),
            selected=bool(sub),pair=sub["pair"] if sub else None,
            measured_single_changes=5 if sub else 0,
            changed_condition_hits=sum(sub[f] for f in ("height","speed","lift","drag","density")) if sub else None,
            changed_whole_hit=sub["whole"] if sub else None,
            proven_infeasible=False))
    counts=Counter(r["original_evidence"] for r in output)
    check(counts==dict(morph_witness=4,fixed_only=4,unresolved=120),"historical group definition")
    paired=[r for r in output if r["selected"]]
    info=dict(original=counts,selected=len(paired),unmeasured=counts["unresolved"]-len(paired),
              same_condition_new_hits=sum(q["original_replay_hit"] for q in paired),
              any_single_change_hits=sum(q["changed_condition_hits"]>0 for q in paired),
              whole_or_single=sum(q["changed_condition_hits"]>0 or q["changed_whole_hit"] for q in paired),
              no_hit_in_measured_variants=[q["case"] for q in paired
                                          if not q["changed_whole_hit"] and not q["changed_condition_hits"]])
    return output,info
