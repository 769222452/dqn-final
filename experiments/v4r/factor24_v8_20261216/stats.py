"""Descriptive matched contrasts on a preselected study, never an estimated success rate."""
from collections import Counter
import numpy as np
from experiments.v4r.teacher_pairs32_20261216.protocol import check
from experiments.v4r.v8_pairs96_20261216.history import HIT,MISS,category
from .design import FACTORS


def streak_before(history):
    """Consecutive student hits ending at the checkpoint, no information from the next one."""
    n=0
    for h in history[::-1]:
        if not h:break
        n+=1
    return n


def stability(a):
    counts=[]
    flips=[]
    keys=sorted(a.key)
    for n in (6,7,8):
        for k in keys:
            h=[r[k][1]==HIT for r in a.m[1:n+1]]
            new=a.m[n+1][k]
            streak=streak_before(h)
            old=a.m[n][k]
            if h[-1]:
                bucket="1-2" if streak<=2 else "3-5" if streak<=5 else "6+"
                counts.append(dict(case=k,scenario=a.key[k],fold=a.fold[k],layer=k[-1],
                                   generation=n,bucket=bucket,streak=streak,lost=new[1]!=HIT))
            if n==8 and h[-1]!=(new[1]==HIT):
                flips.append(dict(case=k,scenario=a.key[k],fold=a.fold[k],layer=k[-1],
                                  movement="lost" if h[-1] else "recovered",
                                  hits_before_v8=sum(h[:-1]),V8_streak=streak,
                                  track="".join("Y" if v else "N" for v in h+[new[1]==HIT]),
                                  flips_V3_to_V8=sum(x!=y for x,y in zip(h[2:],h[3:])),
                                  V8_outcome=category(old),V9_outcome=category(new),
                                  V8_G=old[2],V9_G=new[2]))
    check(len(flips)==43 and len({r["scenario"] for r in flips})==42,"unexpected transitions")
    table=[]
    for n in (6,7,8):
        for fold in ("all","fit","holdout"):
            for bucket in ("1-2","3-5","6+"):
                group=[r for r in counts if r["generation"]==n and r["bucket"]==bucket
                       and (fold=="all" or r["fold"]==fold)]
                loss=sum(r["lost"] for r in group)
                table.append(dict(parent=n,child=n+1,fold=fold,bucket=bucket,n=len(group),loss=loss,
                                  proportion=loss/len(group) if group else None))
    return flips,table,counts


def percentile(x):
    return np.quantile(x,[.025,.975]).tolist()


def group(rows):
    """Both denominators stay fixed. Summarize measured shifts and all failure types."""
    delta=np.array([q["G"]-q["base_G"] for q in rows])
    return dict(n=len(rows),hits=sum(q["hit"] for q in rows),losses=sum(q["base_hit"] and not q["hit"] for q in rows),
                gains=sum(not q["base_hit"] and q["hit"] for q in rows),
                increased=int(np.sum(delta>0)),same=int(np.sum(delta==0)),decreased=int(np.sum(delta<0)),
                mean_G=float(np.mean([q["G"] for q in rows])),delta_G=float(delta.mean()),
                median_delta_G=float(np.median(delta)),outcomes=dict(Counter(q["failure_category"] for q in rows)),
                changed_execution=sum(q["execution_different"] for q in rows),
                unchanged_state=sum(not q["trajectory_different"] for q in rows),
                complete=sum(q["failure_category"] in (HIT,MISS) for q in rows))


def describe(rows):
    check(len(rows)==240 and len({(r["pair"],r["arm"],r["factor"]) for r in rows})==240,
          "missing factor contrasts")
    pairs=sorted({r["pair"] for r in rows})
    check(len(pairs)==24,"missing pairs")
    by={(x["pair"],x["arm"],x["factor"]):x for x in rows}
    blocks=sorted({(r["layer"],r["distance_group"]) for r in rows})
    check(len(blocks)==4,"strata changed")
    rng=np.random.default_rng(12016)
    resampling=[]
    for layer,dist in blocks:
        pos=[i for i,k in enumerate(pairs) if (by[k,"H","speed"]["layer"],by[k,"H","speed"]["distance_group"])==(layer,dist)]
        check(len(pos)==6,"stratum size")
        resampling.append(rng.choice(pos,(10000,6)))
    sample=np.hstack(resampling)
    factors={}
    for f in FACTORS:
        data={}
        for arm in ("H","C"):
            items=[by[k,arm,f] for k in pairs]
            armstats=group(items)
            for part in ("F","M","near","far"):
                armstats[part]=group([x for x in items if part in (x["layer"],x["distance_group"])])
            data[arm]=armstats
        data["paired_changes"]=sum(by[k,"H",f]["hit"] and not by[k,"C",f]["hit"] for k in pairs)
        if all(x["base_ok"] for x in rows):
            for arm in ("H","C"):
                block=[by[k,arm,f] for k in pairs]
                g=np.array([x["G"]-x["base_G"] for x in block])
                flip=np.array([x["hit"]!=x["base_hit"] for x in block])
                data[arm]["delta_interval"]=percentile(g[sample].mean(axis=1))
                data[arm]["flip_interval"]=percentile(flip[sample].mean(axis=1))
        factors[f]=data
    coverage=[]
    for k in pairs:
        for arm in ("H","C"):
            sub=[by[k,arm,f] for f in FACTORS]
            seen=[x["factor"] for x in sub if x["hit"]!=x["base_hit"]]
            coverage.append(dict(pair=k,arm=arm,case=sub[0]["original_case"],layer=sub[0]["layer"],
                                 distance_group=sub[0]["distance_group"],matched=sub[0]["base_ok"],
                                 orig=sub[0]["base_hit"],whole=sub[0]["whole_hit"],flip_count=len(seen),
                                 flipped=" ".join(seen),**{x["factor"]:x["hit"] for x in sub}))
    desc={}
    for arm in ("H","C"):
        c=[x for x in coverage if x["arm"]==arm]
        desc[arm]=dict(any_flip=sum(x["flip_count"]>0 for x in c),
            whole_flip=sum(x["whole"]!=x["orig"] for x in c),
            only_whole=sum(not x["flip_count"] and x["whole"]!=x["orig"] for x in c),
            only_single=sum(x["flip_count"]>0 and x["whole"]==x["orig"] for x in c),
            multiple=sum(x["flip_count"]>1 for x in c),
            unsupported=[x["pair"] for x in c if not x["flip_count"] and x["whole"]==x["orig"]])
    return factors,coverage,desc
