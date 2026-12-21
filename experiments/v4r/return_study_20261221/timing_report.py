"""Rebuild the paired comparisons from archived evidence. No rollout calls."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import run
from return_study.records import require, put, encode, load, digest, sha
from return_study.diagnose import csvfile
from timing_study.analysis import analyze, raw_timing, compare, index, STARTS
from timing_study.figures import draw


def compare_timing(refs,forks):
    """Earlier vs later at fixed offset/duration, retaining every baseline task."""
    ids=sorted(c for c in refs if refs[c]["split"]=="fit")
    summary=[]
    for d in (-1,1):
        for length in (12,48):
            def trial(t):
                return [forks[(c,t,d,length)] if t in refs[c]["reached"] else refs[c] for c in ids]
            late=trial(STARTS[-1])
            for t in STARTS[:-1]:
                summary.append(dict(earlier=t,later=STARTS[-1],direction=d,length=length,
                                    **compare(trial(t),late)))
    return summary


def detail(folder,spec,data,ident):
    """Keep nominal/real Mach margins separate from normalized all-constraint minima."""
    by={c["case_id"]:c for c in spec["cases"]}
    failure=[]
    for r in data["rows"]:
        cid=r["case_id"]
        if r["split"]!="low":
            continue
        original,_=load(folder/"flights"/cid/"parent.json.gz",ident,dict(
            case=digest(by[cid]),policy=spec["policy"]))
        result=original["row"]
        s=result["evidence_stats"]
        tx=original["transactions"]
        last=tx[-1]
        binding=min(s["minimum_margins"],key=s["minimum_margins"].get,default=None)
        failure.append(dict(case_id=cid,range_km=r["demand_km"],target_mps=r["demand_mps"],
            category=r["failure_category"],end=r["t_end"],t_last=last["t"],
            final_committed=last["mach"] is not None,final_checks=sum(map(len,last["checked"])),
            last_reasons=encode(dict(Counter(item for group in last["reasons"]
                for item in group if item))).decode(),
            final_oracle_events=last["oracle_events"],all_oracle_attempts=s["oracle_attempts"],
            all_oracle_accepted=s["oracle_accepted"],
            smallest_normalized_constraint=binding,
            normalized_value=s["minimum_margins"].get(binding),
            min_mach_headroom=r["truth_min"],matched_nominal=r["nominal_at_truth_step"],
            truth_min_step=r["truth_step_s"],wall_s=r["wall_s"]))
    return failure


def both(main,edge):
    m,_,_,_=raw_timing(main)
    e,_,_,_=raw_timing(edge)
    require(m["schema"]=="timing/1" and e["schema"]=="edge/1"
            and m["history"]==e["history"] and m["policy"]==e["policy"],"wrong study")
    for get in (lambda c:c["scenario"]["seed"],
                lambda c:(c["target"]["range_km"],c["target"]["speed_mps"])):
        require(set(map(get,m["cases"])).isdisjoint(map(get,e["cases"])),"supplement leakage")
    for folder in (main,edge):
        info=analyze(folder)
        spec,ident,data,sig=raw_timing(folder)
        low=detail(folder,spec,data,ident)
        csvfile(folder/"low_audit.csv",low,list(low[0]))
        print(spec["schema"],info["records"],info["low"]["events"],
              info["low"]["near_intervals"],"near intervals")
        if folder==main:
            parents,forks=index(spec,data["rows"],data["missing"])
            timing=compare_timing(parents,forks)
            csvfile(folder/"earlier_vs_576.csv",timing,list(timing[0]))
            # Never overwrite a previous evidence graphic with changed bytes.
            dest=folder/"figures"
            if not (dest/"manifest.json").exists():
                with TemporaryDirectory() as work:
                    draw(work,data["rows"],spec["cases"])
                    proofs={}
                    for path in sorted(Path(work).iterdir()):
                        if path.is_file():
                            buf=path.read_bytes()
                            put(dest/path.name,buf)
                            proofs[path.name]=sha(buf)
                    require(len(proofs)==4,"missing figure export")
                    put(dest/"manifest.json",encode(dict(ledger=sig,files=proofs)))
            else:
                from return_study.records import unpack
                proof=unpack((dest/"manifest.json").read_bytes())
                require(proof["ledger"]==sig and len(proof["files"])==4
                        and all(sha((dest/name).read_bytes())==blob for name,blob in
                                proof["files"].items()),"stale plot archive")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--main",required=True,type=Path)
    cli.add_argument("--edge",required=True,type=Path)
    args=cli.parse_args()
    both(args.main,args.edge)
