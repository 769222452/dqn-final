"""Prospective protocol. No tuning on the previously viewed development/admission cases."""
from pathlib import Path
from return_study import cohorts
from return_study.identity import open_study, design, git, policies, HERE, ROOT
from return_study.records import require, digest, put, encode, unpack, sha
from .flight import STARTS, ARMS, WINDOW

HISTORY="8bf361e7e8256e55d395ec82b5abeacd5d5191c24326a89123307bcbdb956458"
FIRST=43_900_000
BASE="2740076e5316f2ceb9f074392988c5659aef9a39"


def low_panel():
    # Four cells of the frozen M sampler. Cross the first draw in each with
    # four new L2 seed fields. Historical controller outcomes are never read.
    samples=cohorts.paired_design._draw(cohorts.CFG,FIRST)["M"]
    blocked,seen,bins=cohorts._archive()
    for size in ("smoke","full"):
        for rows in cohorts.make(size).values():
            for c in rows:
                blocked.add(c["scenario"]["seed"])
                seen.add((c["target"]["range_km"],c["target"]["speed_mps"]))
    cells=[]
    for dlo,dhi in ((1800,1950),(2050,2200)):
        for vlo,vhi in ((1050,1075),(1075,1100)):
            x,y=next((x,y) for x,y in samples if dlo<=x<dhi and vlo<=y<vhi and (x,y) not in seen)
            cells.append((x,y,"M",*cohorts._support(x,y,bins)))
    out=[]
    for seed in range(FIRST,FIRST+4):
        require(seed not in blocked,"historical weather overlap")
        for j,target in enumerate(cells):
            c=cohorts._case("low",seed,j,target)
            c["target_id"]=c["target"]["name"]="low_target_"+str(j)
            out.append(c)
    return out


def freeze(history):
    origin=open_study(history,HISTORY,live=True)
    fit=design("cross")["fit"]
    require(fit==origin["cases"]["fit"] and len(fit)==8,"unexpected fit design")
    ref={}
    for c in fit:
        loc=history/"rollouts"/"fit"/c["case_id"]/"parent.json.gz"
        ref[c["case_id"]]=sha(loc.read_bytes())
    models=policies(history)
    paths=[HERE.parent/"timing_run.py",*sorted((HERE.parent/"timing_study").glob("*.py"))]
    # Only the flight protocol and entry point define collection identity.
    paths=[p for p in paths if p.stem in {"timing_run","__init__","flight","margins","protocol","pool"}]
    files={p.relative_to(HERE.parent).as_posix():sha(p.read_bytes()) for p in paths}
    require(len(files)==6 and not git("status","--porcelain","--",*map(str,paths)) and
            not git("diff","--name-only",BASE,"--",".","../run.py"),"unfrozen program")
    return dict(schema="timing/1",base=BASE,history=HISTORY,solver=origin["solver"]["commit"],
                driver=git("log","-1","--format=%H","--",*map(str,paths)),files=files,
                cases=fit+low_panel(),reference_receipts=ref,policy=models["v12"]["sha256"],
                training=False,seconds=8,starts=list(STARTS),arms=[list(a) for a in ARMS],
                window=WINDOW,action="relative offset of frozen live lift level; clamp to 0..4",
                low_seed=FIRST,nominal_band_mach=.01,scope="diagnostic, fit only, no adoption")


def verify(history,spec):
    open_study(history,HISTORY)
    for path,checksum in spec["files"].items():
        require(sha((HERE.parent/path).read_bytes())==checksum,"worker source drift")
    actor=policies(history)["v12"]
    require(actor["sha256"]==spec["policy"],"policy drift")
    return actor
