"""Post-DAgger design. No dependency on historical policy weights or evaluation outcomes."""
from copy import deepcopy
from collections import Counter
import random
import re
from . import contract as t, space, learn
from .contract import c, ca, pc, digest, check, np, file_sha256, search
from early17 import learning as timing

BATCH = 24
FIRST = dict(search=49100000, timing=49200000, admit=49300000, evaluation=49400000)
COUNTS = dict(search=BATCH*4, timing=120, admit=192, evaluation=672)
BASE = dict(mode="base")
ALWAYS = next(name for name, window in timing.ACTIONS.items() if tuple(window) == (0, 1200))
METHODS = ("student", "student_full", "ars", "ars_full", "ars_constant", "adaptive")
LIMIT = 4*BATCH*10 + 120*(len(timing.ACTIONS)+2) + 3 + len(METHODS)*(192+672)
ARS = {k:search.SPEC[k] for k in ("algorithm_seed","directions","rounds","elite","scale",
                                   "sigma","alpha","sd_floor","radius","trial_radius")}
DESIGN = dict(schema="adaptive17/center/refine/1", seed=17, fields=FIRST, sizes=COUNTS,
              sampling_seed=20261225049100, bounds=[2225,2275,1400,1500], workers=t.WORKERS,
              methods=METHODS, budget=LIMIT, ars=ARS, batch=BATCH, weight=.25,
              reward="original G on matched entire flights including failures, without zero-tier intervention",
              timing=dict(windows=timing.ACTIONS, cols=timing.COLS, settings=timing.SETTINGS, ridge=timing.RIDGE,
                          folds=5, exclude="any interrupted or violating fit flight for schedule"),
              gate="adaptive vs student_full, strict hit and G improvements plus inherited group and safety checks",
              evaluation="new paired diagnostics only after freezing, no official test access")


def cohorts():
    """Four equal-area strata per batch. All new fields and new targets for every stage."""
    check(space.CENTER_ONLY and list(space.BOUNDS)==DESIGN["bounds"] and space.SHAPE==(2,2)
          and DESIGN["sampling_seed"]>space.SEED+1400
          and len(timing.ACTIONS)==22 and ARS["rounds"]==4 and ARS["directions"]==4,
          "incorrect refinement profile")
    cells = space.initialize()["cells"]
    draws = {}
    registry = set()
    for i,(split,n) in enumerate(COUNTS.items()):
        rng = random.Random(DESIGN["sampling_seed"]+i)
        batch = BATCH if split=="search" else n
        items = []
        for _ in range(n//batch):
            keys = sorted(cells)*(batch//4)
            rng.shuffle(keys)
            for key in keys:
                xy = space._draw(rng, cells, key, split)
                seed = FIRST[split]+len(items)
                name = f"ref17_{split}_{seed}_0"
                check(space.locate(*space._xy(xy))==key, "target escaped stratum")
                target = dict(name=name, range_km=xy["range_km"], speed_mps=xy["speed_mps"])
                case = dict(case_id=name,target_id=name,scenario_id=f"L2_{seed}",scenario=c.asdict(
                    c.scenario("L2",seed,c.CFG)),slot=0,split=split,stream=17,target=target)
                items.append(dict(xy,case=case,split=split))
        check(len(items)==n and Counter(x["cell"] for x in items)==dict.fromkeys(cells,n//4),
              "bad refinement allocation")
        check(min(x["case"]["scenario"]["seed"] for x in items)>max(t.START.values())+70000,
              "overlap with parent disturbance stream")
        t.claim(items,registry)
        draws[split] = items
    return ca.json_value(draws)


def verified_student(path, expected_id):
    """Read only the frozen center student's lineage. No evaluation rows are read."""
    return _verified_student(path, expected_id, c.read(path/"complete.json"))


def _verified_student(path, expected_id, done):
    def source(rel):
        p=path/rel
        check(not p.is_symlink() and file_sha256(p)==done["files"][rel], "changed parent "+rel)
        return c.read(p)
    info=source("identity.json")
    uid=info["id"]
    check(re.fullmatch("[a-f0-9]{64}",expected_id) and expected_id==uid==done["experiment"]
          and uid==digest({k:v for k,v in info.items() if k!="id"}), "wrong parent identity")
    check(info["design"]==ca.json_value(t.SPEC) and space.CENTER_ONLY and info["fit"]==ca.json_value(learn.SPEC)
          and info["runtime"]["config"]==c.CFG and info["runtime"]["source"]["commit"]==c.LEGACY_PIN
          and info["teacher_sha"]==c.teacher_model()["sha256"],"incompatible center training")
    history=source("history.json")
    frozen=source("frozen.json")
    dag=source("dagger_frozen.json")
    check(frozen["key"]==uid==dag["key"] and frozen["decisions"]==dag["gate_history"]==digest(history)
          and len(history)==13 and dag["reason"]=="ROUND_LIMIT", "incomplete training")
    chosen,generation=None,None
    for i,h in enumerate(history):
        check(h["generation"]==i and h["experiment"]==uid and h["parent"]==chosen
              and h["stage"]==("DAgger" if i else "BC") and type(h["accepted"]) is bool
              and (i or h["accepted"]) and source(f"decisions/g{i:02d}.json")==h,
              "parent decision history")
        if h["accepted"]:
            chosen=h["candidate"]
            generation=i
        check(h["model"]==chosen, "wrong parent rollback")
    check(chosen==dag["model"]==frozen["models"]["dagger"]==frozen["applied"]
          and chosen not in t.HIST.values() and re.fullmatch("[a-f0-9]{64}",chosen),
          "expected a fresh frozen student")
    p=pc.verify_policy(source("models/"+chosen+".json"),cfg=c.CFG)
    ident=p["fit_identity"]
    check(p["sha256"]==chosen and p["seed"]==17 and p["drag_model"]==c.teacher_model()
          and ident["experiment"]==uid and ident["arm"]=="morph" and ident["variant"]=="adaptive17"
          and ident["generation"]==generation and ident["parent"]==history[generation]["parent"],
          "wrong student weights")
    return p,info


def offset(student,theta,key):
    """ARS changes the six output biases of the correction network only."""
    theta=np.asarray(theta,float)
    check(theta.shape==(6,) and np.isfinite(theta).all() and np.max(abs(theta))<=ARS["trial_radius"],
          "illegal ARS perturbation")
    if not theta.any():
        return student
    p=deepcopy(student)
    dz=search.offsets(theta)
    p["correction_head"][-1]=(np.asarray(p["correction_head"][-1])+dz).tolist()
    p["adaptive_ars"]=dict(parent=p.pop("sha256"),experiment=key,theta=theta.tolist(),offset=dz.tolist())
    p["sha256"]=digest(p)
    return pc.verify_policy(p,cfg=c.CFG)


def forced(name):
    check(name in timing.NAMES,"invalid schedule")
    return dict(BASE) if name=="base" else dict(mode="forced",name=name)


def roles(student,ars,rule,constant):
    full=forced(ALWAYS)
    return dict(student=(student,BASE),student_full=(student,full),ars=(ars,BASE),ars_full=(ars,full),
                ars_constant=(ars,forced(constant)),adaptive=(ars,rule))


def decide(points,rows):
    """One prespecified candidate. Controls never compete on this panel."""
    check(points==cohorts()["admit"] and set(rows)==set(METHODS), "admission panel changed")
    a,b=rows["student_full"],rows["adaptive"]
    counts=Counter(x["cell"] for x in points)
    groups=dict.fromkeys(counts,"core")
    strata=dict(cell_groups=groups, protected_counts=dict(counts),plan_digest=digest(points))
    result=t._paired_gate(points,a,b,strata)
    reasons=result["reasons"]
    if result["candidate_metrics"]["hits"]==result["parent_metrics"]["hits"]:
        reasons.append("NO_HIT_GAIN")
    if any(y["failed"] and not x["failed"] for x,y in zip(a,b,strict=True)):
        reasons.append("NEW_INTERRUPTION")
    return dict(result,accepted=not reasons,selected="student_full" if reasons else "adaptive")
