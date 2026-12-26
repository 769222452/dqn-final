"""Seed 17. Reuse the verified center trajectory corpus, never its partial final results."""
from collections import Counter
import random
from . import contract as t, space, flights, training_checkpoint as checkpoint
from .contract import c, ca, check, digest, file_sha256, pc

SOURCE = "9e5b02228d27c88f199536f7d554bb3cb0d0ba7de29c1b5b75746cbb83db0e1b"
FREEZE = "de1e90e058ea4ed6b3a3250b89d32045f03e2313558f7d36a01ef2b43991d82c"
# Independently archived by the previous experiment before this study was proposed.
RECORD = "5e38e17b7cdafc47b55148fb426c45d2a61fb38da4bdb3504d6461a69a3515c6"
BC = "2aa3160e1a7ae854fe7a8d22207b4211f381d4c9f6e67f7a6794ac60e5af7a3b"
FIRST = "7ad529683dc00569f827a3599479655f880b33adb0191b22e47b15663b7d9a08"
OLD12 = "60ae190fea5eebc133a3b827331b44be8e1eea0b085297bd57a74489d069eaab"
PANELS = {"heads":(50100000,192), "evaluation":(50200000,672)}
BUDGET = 192*4+11*(192+384)+672*4
DESIGN = dict(schema="adaptive17/sequential/1", seed=17, source=SOURCE, record=RECORD,
              fields=PANELS, sampling_seed=2026122451700, workers=96, new_flights=BUDGET,
              collector="previous fitted candidate even if rejected", fit_parent="collector",
              common="BC, first fit and first gate, 13 teacher panels and 12 admission panels",
              champion="original gate relative to currently retained policy, all four cells protected",
              stop="after 12 updates, no rollback of the training model", expansion=False,
              diagnostic="g12 alternate final fit: pool new and historical fields, retain gap bonus",
              selection_closed="before 672 fresh paired tasks; no test set")


def new_panels(registry):
    check(space.CENTER_ONLY and tuple(space.BOUNDS)==(2225,2275,1400,1500)
          and t.WORKERS==DESIGN["workers"] and t.SPEC['round_limit']==12, "center required")
    cells=space.initialize()["cells"]
    out={}
    for i,(split,(first,n)) in enumerate(PANELS.items()):
        rng=random.Random(DESIGN['sampling_seed']+i)
        keys=sorted(cells)*(n//4)
        rng.shuffle(keys)
        points=[]
        for j,key in enumerate(keys):
            draw=space._draw(rng,cells,key,split)
            seed=first+j
            name=f'seq17_{split}_{seed}_0'
            target=dict(name=name,range_km=draw['range_km'],speed_mps=draw['speed_mps'])
            check(space.locate(*space._xy(draw))==key,"invalid diagnostic stratum")
            case=dict(case_id=name,target_id=name,scenario_id=f"L2_{seed}",scenario=c.asdict(
                c.scenario("L2",seed,c.CFG)),slot=0,split=split,stream=17,target=target)
            points.append(dict(draw,case=case,split=split))
        check(Counter(p["cell"] for p in points)==dict.fromkeys(cells,n//4),"panel counts")
        t.claim(points,registry)
        out[split]=points
    return ca.json_value(out)


def admission(points,g):
    cells=space.initialize()["cells"]
    check(1<=g<=12 and len(points)==192 and all(x['generation']==g and x['split']=='admit'
          and x['admission_group']=='core' and x['protected_quota']==48
          and space.locate(*space._xy(x))==x['cell'] for x in points),"wrong center admission")
    counts=Counter(x['cell'] for x in points)
    check(counts==dict.fromkeys(cells,48),"unbalanced protected cells")
    return dict(generation=g,fit_generation=g,plan_digest=digest(points),
                cell_groups=dict.fromkeys(cells,'core'),group_counts={k:192 if k=='core' else 0
                for k in t.SPEC['gate']['strata']},protected_counts=dict(counts),minimum_n=space.MIN_N,
                sufficient_cells=sorted(cells),insufficient_cells=[],coverage_status='FULL_QUOTA')


def training_panels(path,history):
    registry=set()
    state=space.initialize()
    out=[]
    for g in range(13):
        parts={}
        for split,n in (("fit",160),("hold",32),("admit",192)):
            rows=c.read(path/f"targets/{g:02d}_{split}.json")
            draws=space.propose(state,g,n,split,focus=list(state["cells"]) if split=="admit" else None)
            check(rows==t.cases(draws,g,split),"different training targets")
            t.claim(rows,registry)
            parts[split]=rows
        if g:
            check(admission(parts['admit'],g)==history[g]['admission'],"admission gate assignment drift")
        out.append(parts)
    return out,new_panels(registry)


def check_center_runtime(before, current):
    """The legacy and current drivers differ only by the explicitly pinned source revision."""
    check(before["source"]["commit"] == c.LEGACY_PIN and current["source"]["commit"] == c.PIN,
          "center source revision drift")
    for k in ("physics", "config", "teacher", "actor_source"):
        check(current[k] == before[k], "changed training dependency " + k)
    center = (t.BASE/"center17.py").read_bytes()
    pins = f"LEGACY_PIN='{c.LEGACY_PIN}'\nPIN='{c.PIN}'".encode()
    check(center.count(pins) == 1 and current["code"]["center17.py"] == c.sha(center),
          "unbound center driver")
    legacy = center.replace(pins, f"PIN='{c.LEGACY_PIN}'".encode())
    check({**current["code"], "center17.py": c.sha(legacy)} == before["code"],
          "changed center execution code")


def prepare(path):
    from . import refine_design
    record=checkpoint.training_record(path,SOURCE,FREEZE)
    check(digest(record)==RECORD,"training record not identical to independently archived receipt")
    bc,old=refine_design._verified_student(path,SOURCE,record)
    h=c.read(path/"history.json")
    check(bc["sha256"]==BC and h[1]["candidate"]==FIRST and h[-1]["candidate"]==OLD12 and
          all(x["parent"]==BC and not x["accepted"] for x in h[1:]),"unexpected original run")
    def model(sha):
        return pc.verify_policy(c.read(path/"models"/(sha+".json")),cfg=c.CFG)
    training,panels=training_panels(path,h)
    env=ca.json_value(t.identity(digest(panels['evaluation'])))
    check_center_runtime(old["runtime"], env["runtime"])
    # Pin both versions across the addition of trajectory verification. The
    # simulator, selector, and task sampling code are unchanged.
    check(old["study_files"]["adaptive17/flights.py"] ==
          "cf49b968d2a5887f1e98b231e30657512da3d91fca312b165128a1778f23a5aa"
          and file_sha256(t.SRC/"flights.py") ==
          "180d61fd608d3ecf988e4f8379361da884c06db638ef759eb23a50e89c52b7c2"
          and old["study_files"]["adaptive17/space.py"] == file_sha256(t.SRC/"space.py"),
          "different execution or sampling")
    body=ca.json_value(dict(design=DESIGN,environment=env,source_training=record,
                             original_revision=old["revision"],training_sha=digest(training),
                             panel_sha={k:digest(v) for k,v in panels.items()}))
    return dict(body,id=digest(body)),training,panels,h,bc,model(FIRST),model(OLD12)


def archive(root,tag,key,points,roles,collect):
    """Read a complete batch, binding every trajectory to its original policy, panel and outcome."""
    from .curriculum_source import SEQ_ID
    # A center import can run inside an Open process. Resolve the initial CL
    # from the sealed experiment, and the policy from the verified source.
    from .arm import PAIRED
    legacy_center = not PAIRED and key in (SOURCE, SEQ_ID)
    policies = {m["sha256"]:pc.verify_policy(m,cfg=c.CFG) for m in roles.values() if m is not None}
    check(all(m["seed"] == c.SEED and m["drag_model"] == c.teacher_model() for m in policies.values()),
          "archive policy identity")
    actors={k:m['sha256'] if m else None for k,m in roles.items()}
    meta=dict(schema='adaptive17/jobs1',experiment=key,tag=tag,models=actors,collect=collect,
              teacher=c.teacher_model()['sha256'],points=points)
    folder=root/'packets'/tag
    pk=digest(meta)
    check(c.read(folder/'jobs.json')==dict(key=pk,**meta),"changed jobs")
    receipt=c.read(folder/'receipt.json')
    jobs={f'{m}.{j}.json.gz':(p['case'],h,c.LABEL if collect or h is None else c.NET)
          for m,h in actors.items() for j,p in enumerate(points)}
    check(receipt['key']==pk and receipt['n']==len(jobs) and
          receipt['blocks']==flights.manifest(folder),"changed sealed batch")
    result={}
    for block in receipt['blocks']:
        flights.unpack((folder/block).read_bytes(),pk,jobs,result,collect,attested=True,
                       policies=policies,legacy_center=legacy_center)
    check(set(result)==set(jobs),"incomplete archive")
    rows={m:[result[f'{m}.{i}.json.gz'] for i in range(len(points))]for m in roles}
    check(digest({m:[d['row'] for d in arr]for m,arr in rows.items()})==receipt['rows'],
          "replayed outcome mismatch")
    return rows


def collection(path,parts,g,bc):
    # The teacher ran independently of the student. For g>=2 discard old student
    # visits, including every label. Generate relabels only on the new collector.
    models={"teacher":None}
    if g:
        models["student"]=bc
    v=archive(path,f'g{g:02d}_collect',SOURCE,parts['fit']+parts['hold'],models,True)
    if g>=2:
        del v["student"]
    return v
