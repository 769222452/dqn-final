"""Predefined paired contrasts and raw matched-in-time margins. No policy fitting."""
from collections import Counter, defaultdict
from statistics import fmean, median
from pathlib import Path

from return_study.records import require, load, sha, digest, encode, unpack, put
from return_study.diagnose import csvfile
from .margins import summarize_mach
from .flight import ARMS, STARTS

VIOLATION="PHYSICAL_CONSTRAINT_VIOLATION"
REFUSAL="CERTIFICATION_REJECTED"
COMPLETE=("COMPLETED_HIT","COMPLETED_MISS")


def compare(new,baseline):
    require(len(new)>0 and len(new)==len(baseline)
            and len({r["case_id"] for r in new})==len(new), "invalid denominator")
    for r,b in zip(new,baseline,strict=True):
        require(all(r[k]==b[k] for k in ("case_id","target_id","scenario_id","demand_km","demand_mps")),
                "not a paired comparison")
    gains=sum(a["hit"] and not b["hit"] for a,b in zip(new,baseline))
    losses=sum(not a["hit"] and b["hit"] for a,b in zip(new,baseline))
    diff=[a["G"]-b["G"] for a,b in zip(new,baseline)]
    return dict(n=len(new),hits=sum(x["hit"] for x in new),gains=gains,losses=losses,net_hits=gains-losses,
                mean_delta_G=fmean(diff),median_delta_G=median(diff),
                positive=sum(x>0 for x in diff),negative=sum(x<0 for x in diff),zero=diff.count(0.),
                violation=sum(x["failure_category"]==VIOLATION for x in new),
                certification_refusal=sum(x["failure_category"]==REFUSAL for x in new),
                completed_misses=sum(x["failure_category"]=="COMPLETED_MISS" for x in new),
                other_failure=sum(x["failure_category"] not in (*COMPLETE,REFUSAL,VIOLATION) for x in new))


def index(spec,rows,missing):
    design={c["case_id"]:c for c in spec["cases"]}
    refs={r["case_id"]:r for r in rows if r["t"] is None}
    require(len(refs)==sum(r["t"] is None for r in rows)==len(design) and refs.keys()==design.keys(),
            "parent panel differs")
    forks={(r["case_id"],r["t"],r["direction"],r["length"]):r for r in rows if r["t"] is not None}
    require(len(forks)+len(refs)==len(rows),"duplicate arm")
    expected=set()
    gaps=[]
    for c,x in refs.items():
        require(x["split"]==design[c]["split"] and x["scenario_id"]==design[c]["scenario_id"]
                and x["target_id"]==design[c]["target_id"],"case changed")
        if x["split"]!="fit":
            continue
        for t in STARTS:
            if t in x["reached"]:
                expected.update((c,t,d,l) for d,l in ARMS)
            else:
                gaps.append([c,t,x["failure_category"]])
    require(sorted(gaps)==sorted(missing) and set(forks)==expected,"missing or unexpected arm")
    for (c,t,d,l),x in forks.items():
        base=refs[c]
        require(x["parent_sha256"]==base["record_sha256"] and x["baseline_hit"]==base["hit"]
                and x["G"]-base["G"]==x["delta_return"], "receipt mismatch")
        if d==0:
            require(x["delta_return"]==0 and x["hit"]==base["hit"] and
                    x["first_difference_s"] is None,"replay not identical")
    return refs,forks


def contrasts(refs,forks):
    f=[c for c in sorted(refs) if refs[c]["split"]=="fit"]
    tables=[]
    for t in STARTS:
        for d in (-1,1):
            for l,ctrl in ((12,0),(48,0),(48,12)):
                # A branch cannot affect a flight that stopped before t.
                # Keep those cases in the intention-to-intervene denominator,
                # without creating a training label for an unreached action.
                new=[forks[c,t,d,l] if t in refs[c]["reached"] else refs[c] for c in f]
                anchor=[forks[c,t,d,ctrl] if ctrl and t in refs[c]["reached"] else refs[c]
                        for c in f]
                rows=[x for x in new if x["t"] is not None]
                tables.append(dict(start=t,direction=d,length=l,control_length=ctrl,
                                   measured=len(rows),requests=sum(x["attempted"] for x in rows),
                                   not_saturated=sum(x["unsaturated"] for x in rows),
                                   execution_changed_vs_v12=sum(
                                       x["first_difference_s"] is not None for x in rows),
                                   **compare(new,anchor)))
    diagnostic=[]
    for c in f:
        b=refs[c]
        choices=[x for (k,t,d,l),x in forks.items() if k==c and d]
        def rank(x):
            return x["G"]
        best=max([b,*choices],key=rank)
        changes=[x for x in choices if x["first_difference_s"] is not None]
        diagnostic.append(dict(case_id=c,area=b["area"],scenario=b["scenario_id"],
            D=b["demand_km"],V=b["demand_mps"],baseline_hit=b["hit"],base_G=b["G"],
            base_dD=b["dD_km"],base_dV=b["dV_mps"],alternatives=len(choices),
            changed=len(changes),largest_observed_gain=best["G"]-b["G"],best_t=best["t"],
            best_direction=best["direction"],best_length=best["length"],
            any_recovery=not b["hit"] and any(x["hit"] for x in choices),
            any_loss=b["hit"] and any(not x["hit"] for x in choices),
            first_negative_s=min((v for v in b["first_warning"].values() if v is not None),default=None)))
    return tables,diagnostic


def low_report(low,near,eps):
    require(len(low)>0,"missing low panel")
    actual=[m for m in near if m["nominal"]<=eps]
    def counts(xs):
        return dict(n=len(xs),events=dict(Counter(x["failure_category"] for x in xs)),
                    n_lower_violation=sum(x["truth_violation"] is True for x in xs),
                    n_near=sum(x["nominal_min"] is not None and x["nominal_min"]<=eps for x in xs))
    out=counts(low)
    out["per_target"]={key:counts([r for r in low if r["target_id"]==key])
                       for key in sorted({r["target_id"] for r in low})}
    out["per_field"]={key:counts([r for r in low if r["scenario_id"]==key])
                      for key in sorted({r["scenario_id"] for r in low})}
    out.update(committed_intervals=len(near),band=eps,near_intervals=len(actual),
               n_below_nominal=sum(t["truth"]<t["nominal"] for t in actual),
               n_crossing=sum(t["truth"]< -1.e-7 for t in actual),
               worst_step_delta=min((t["truth"]-t["nominal"] for t in actual),default=None))
    return out


def raw_timing(folder):
    meta=unpack((folder/"timing.json").read_bytes())
    spec,ident=meta["spec"],meta["identity"]
    require(digest(spec)==ident and spec["seconds"]==8 and spec["training"] is False,
            "wrong collection")
    data,sig=load(folder/"ledger.json.gz",ident,"ledger")
    return spec,ident,data,sig


def panel_contrasts(spec,refs,forks):
    """The edge extension contains only whole flights and no interventions."""
    schema=spec["schema"]
    expected={"timing/1":{"fit":8,"low":16},"edge/1":{"low":4}}
    require(schema in expected and Counter(x["split"] for x in refs.values())==expected[schema],
            "unexpected experiment panel")
    if schema=="edge/1":
        require(not forks,"unexpected edge intervention")
        return [],[]
    return contrasts(refs,forks)


def analyze(folder):
    spec,ident,data,sig=raw_timing(folder)
    refs,forks=index(spec,data["rows"],data["missing"])
    steps=[]
    for r in data["rows"]:
        c=r["case_id"]
        name="parent" if r["t"] is None else f'{r["t"]:03}_{r["direction"]:+d}_{r["length"]:02}'
        path=folder/"flights"/c/(name+".json.gz")
        require(sha(path.read_bytes())==r["record_sha256"],"raw record differs")
        if r["split"]=="low":
            case=next(k for k in spec["cases"] if k["case_id"]==c)
            original,_=load(path,ident,dict(case=digest(case),policy=spec["policy"]))
            stats=summarize_mach(original["transactions"],original["row"]["evidence_stats"])
            require(all(r[k]==v for k,v in stats.items()), "Mach evidence changed")
            for tx in original["transactions"]:
                if tx["mach"] is None:
                    continue
                steps.append(dict(case_id=c,step_start=tx["t"],**tx["mach"],
                                  truth_minus_nominal=tx["mach"]["truth"]-tx["mach"]["nominal"],
                                  channel=tx["channel"],committed_cl=tx["CL_raw"]))
    low=[x for x in refs.values() if x["split"]=="low"]
    arms,cases=panel_contrasts(spec,refs,forks)
    info=dict(identity=ident,ledger=sig,low=low_report(low,steps,spec["nominal_band_mach"]),
              contrasts=arms,cases=cases,unreached=data["missing"],records=len(data["rows"]),
              source_sha=sha(Path(__file__).read_bytes()))
    for name,items in (("arms",arms),("cases",cases),("low",low),("low_intervals",steps),
                       ("flights",data["rows"])):
        if spec["schema"]=="edge/1" and name in ("arms","cases"):
            continue
        require(items,"nothing to report for "+name)
        flat=[{k:encode(v).decode() if isinstance(v,(list,dict)) else v for k,v in x.items()}
              for x in items]
        csvfile(folder/(name+".csv"),flat,list(dict.fromkeys(k for x in flat for k in x)))
    put(folder/"analysis.json",encode(info))
    return info
