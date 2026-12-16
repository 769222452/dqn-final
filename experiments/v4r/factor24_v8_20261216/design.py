"""Frozen matched design. Generate no new targets, disturbances or test samples."""
from dataclasses import asdict
import numpy as np

from experiments.v4r.teacher_pairs32_20261216 import protocol as v9
from experiments.v4r.teacher_pairs32_20261216.protocol import check,sha,dump
from experiments.v4r.v8_pairs96_20261216 import design as v8
from target_rl.scenario import Scenario,scenario,density_field

MODELS={8:(v8.POLICY,v8.FILE,v8.INDEX,v8.BIND),9:(v9.POLICY,v9.POLICY_FILE,v9.INDEX,v9.BINDING)}
FACTORS=dict(height="dh",speed="dv",lift="k_lift",drag="k_drag",density="seed")
SPEC=dict(schema="V8-one-factor/1",parent="536f98f13143a1ffb21384dfa90e727fb5361e05f13e9380ef957ad9b7b9c9bb",
          parent_index="677ce75b957d70b152a2d7138e81d663e485919019ee5bf246e81ddb43dc18f2",
          source=v8.SOURCE,training=v9.TRAIN,config=v9.CONFIG,pairs=v8.FILES,models=MODELS,
          factors=FACTORS,phase="frozen_diagnostics",seed=17,test=False,training_update=False,
          original="own environment per target, both directions",mode="morph",max_unique=368,
          secondary="replay exactly the 43 V8/V9 changes, no model selection",
          uncertainty="resample paired units within four original groups of six, 10000 draws, seed 12016",
          scope="historical selected cases only",repeat_mismatch="keep raw records but flag attribution")


def field_hash(sc,cfg):
    x,y=density_field(Scenario(**sc),cfg)
    check(len(x)==len(y) and np.isfinite(y).all() and np.min(y)>0,"invalid density profile")
    return sha(np.asarray([x,y],dtype="<f8").tobytes())


def exchange(left,right,factor,cfg):
    k=FACTORS[factor]
    before=left["scenario"]
    donor=right["scenario"]
    mixed=dict(before)
    mixed[k]=donor[k]
    check(set(before)==set(donor)==set(FACTORS.values())|{"level"} and
          donor["level"]==before["level"]=="L2" and
          {col for col in mixed if mixed[col]!=before[col]}=={k},"not one factor")
    expected=donor if k=="seed" else before
    check(field_hash(mixed,cfg)==field_hash(expected,cfg),"spatial field changed")
    return dict(left,scenario=mixed,scenario_id="mix_"+sha(dump(mixed))[:24],
                case_id="x_"+factor+"_"+left["case_id"])


def ref_id(version,k):
    return f"V{version}_"+k


def plan(training,statuses,held,cfg):
    check(sha(dump(training))==v9.TRAIN and len(training)==800,"training manifest")
    cases={x["case_id"]:x for x in training}
    check(len(cases)==800 and all(statuses[i].keys()==cases.keys() for i in (8,9)),"wrong IDs")
    pairs,legs=v8.locked()
    base=v8.schedule(pairs,legs,cases,held)
    flips=sorted(k for k in cases if (statuses[8][k]=="COMPLETED_HIT")!=(statuses[9][k]=="COMPLETED_HIT"))
    check(len(flips)==43 and sum(statuses[8][k]=="COMPLETED_HIT" for k in flips)==36,"wrong changes")
    tasks={}
    def add(key,case,version,kind,**meta):
        check(key not in tasks,"duplicate job")
        tasks[key]=dict(case=case,case_sha=sha(dump(case)),field=field_hash(case["scenario"],cfg),
                         version=version,kind=kind,**meta)
    for p in pairs:
        n=p["pair"]
        for arm,opp in (("H","C"),("C","H")):
            left=base[n+"_"+arm*2]["case"]
            right=base[n+"_"+opp*2]["case"]
            check(statuses[8][left["case_id"]]==("COMPLETED_HIT" if arm=="C" else "COMPLETED_MISS"),
                  "changed historical outcome")
            for c in (left,right):
                sc=c["scenario"]
                check(asdict(scenario(sc["level"],sc["seed"],cfg))==sc,"parent scenario identity")
            for f in FACTORS:
                add(n+"_"+arm+"_"+f,exchange(left,right,f,cfg),8,"exchange",pair=n,arm=arm,
                    original=ref_id(8,left["case_id"]),factor=f,donor=right["case_id"])
    for v in (8,9):
        members=set(flips)
        if v==8:
            members.update(p[col] for p in pairs for col in ("case","reference"))
        for k in sorted(members):
            add(ref_id(v,k),cases[k],v,"replay",factor="V"+str(v),changed=k in flips)
    check(len(tasks)==len({(q["version"],q["case"]["target_id"],sha(dump(q["case"]["scenario"])))
                          for q in tasks.values()})==368,"design cardinality")
    return tasks


def verify(rows,tasks):
    check(len(rows)==len(tasks)==368 and set(tasks)=={r["key"] for r in rows},"missing or extra receipt")
    for r in rows:
        t=tasks[r["key"]]
        check(all(t[k]==r[k] for k in ("case_sha","field","factor","version","kind")),
              "mismatched receipt")
