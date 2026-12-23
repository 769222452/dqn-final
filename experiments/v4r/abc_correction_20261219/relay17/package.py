"""Package this run only. The independent verifier uses Python's standard library."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from ars17.archive import scan
from .offline_check import CORE, FIT, check, digest, parse, safe, sha, verify

SRC = Path(__file__).resolve().parent
ROOT = Path(os.environ["RELAY17_ROOT"]).resolve()
P0 = Path(os.environ["P0S17_ROOT"]).resolve()
ARS = Path(os.environ["ARS17_ROOT"]).resolve()


def git(*args):
    return subprocess.check_output(["git",*args], cwd=SRC).decode().strip()


def index_files():
    check(not git("status", "--porcelain", "--", "."), "commit relay17 files before packaging")
    check(ROOT not in (P0,ARS) and (ROOT/"complete.json").is_file(), "not a completed Relay run")
    check((ROOT/"fixed/complete.json").is_file(), "repair not complete")
    check(any(f.is_file() for f in (ROOT/"review").rglob("*")), "analysis not produced")
    members = {}
    def add(name, source):
        check(safe(name) and name not in members and source.is_file() and not source.is_symlink(),name)
        members[name]=source
    for f in ROOT.rglob("*"):
        if f.is_file():
            add("output/"+f.relative_to(ROOT).as_posix(), f)
    for f in SRC.rglob("*"):
        if f.is_file() and (f.suffix in (".py",".sh",".sbatch",".md") or f.name=="warning.json"):
            add("relay17/"+f.relative_to(SRC).as_posix(),f)
    for pkg in ("app","ars17"):
        for f in (SRC.parent/pkg).glob("*.py"):
            add(pkg+"/"+f.name,f)
    for name in ("center17.py","inputs/center17.yaml","inputs/teacher_source.sha256","inputs/source.sha256"):
        add(name,SRC.parent/name)
    for name in ("smoke.log","smoke.err","tests.txt","tests.log","tests.err","oof.json"):
        p=ROOT.parent/name
        if p.is_file():
            add("checks/"+name,p)
    for f in (ROOT.parent/"static").glob("*"):
        if f.suffix in (".csv",".md"):
            add("static/"+f.name,f)
    for f in (ROOT.parent/"smoke").glob("*.json.gz"):
        add("checks/smoke/"+f.name,f)
    for k in FIT:
        n=f"flights/base/{k}.json.gz"
        add("p0_fit/"+n,P0/n)
    for name in ("protocol.json","cohorts.json","search_design.json","frozen.json","policies/v15.json",
                 "policies/final.json","eval_design.json"):
        add("reference/"+name,ARS/name)
    return members


def archive():
    files = index_files()
    dest = ROOT.parent/"Relay17_verified.zip"
    done = parse((ROOT/"complete.json").read_bytes())
    protocol = parse((ROOT/"protocol.json").read_bytes())
    hashes = {}
    for name,p in sorted(files.items()):
        data = p.read_bytes()
        if p.suffix.lower() not in (".pdf",".png",".jpg",".jpeg"):
            scan(name,data)
        hashes[name] = sha(data)
    fixed_done=parse((ROOT/"fixed/complete.json").read_bytes())
    repair=parse((ROOT/"fixed/protocol.json").read_bytes())
    fixed=dict(job=fixed_done["job"],flights=fixed_done["flights"],model=fixed_done["model"],
               protocol=digest(repair),experiment=repair["run_source"])
    manifest = dict(schema="relay17_evidence/2",files=hashes,job=done["job"],flights=done["flights"],
                    fixed=fixed,scored_job=fixed["job"],invalid_v1_roles=["final","reload"],
                    flight_count=done["flights"]+fixed["flights"],
                    protocol=digest(protocol),commit=git("rev-parse","HEAD"),physics_commit=CORE,seed=17,
                    experiment=protocol.get("run_source"),
                    instructions="Read output/review. Score ONLY output/fixed for the deployed controller. "
                    "Original final and reload roles are invalid due to a clock-key bug. "
                    "The original policy and checks source are in output/v1code. Both jobs are preserved. "
                    "Check the unextracted ZIP with python relay17/offline_check.py "
                    "Relay17_verified.zip. Extract to rerun predictor.fit() with NumPy and P0S17_ROOT set to "
                    "the extracted p0_fit directory. Only the 120 predictor fit rows are included from P0. "
                    "ARS17_ROOT corresponds to reference and RELAY17_ROOT to output. For new simulations "
                    "the full external simulator at physics_commit, matching runtime, compiled libraries, "
                    "aerodynamic database and surrogate assets are required. Do not overwrite archived results.")
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            check(parse(z.read("manifest.json"))==manifest, "existing ZIP differs, refusing overwrite")
        verify(dest)
    else:
        # Write to a unique temporary path first. Only publish after the audit has passed.
        with tempfile.TemporaryDirectory(dir=dest.parent,prefix="relay-package-") as tmp:
            temp=Path(tmp)/dest.name
            with zipfile.ZipFile(temp,"x",zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
                for name,p in sorted(files.items()):
                    mode=zipfile.ZIP_STORED if name.endswith((".gz",".png",".jpg",".pdf"))else zipfile.ZIP_DEFLATED
                    z.write(p,name,compress_type=mode)
                z.writestr("manifest.json",json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2))
            verify(temp)
            if os.name=="nt":
                temp.rename(dest)
            else:
                os.link(temp,dest)
    h=hashlib.sha256()
    with dest.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024**2),b""):
            h.update(chunk)
    side=dest.with_name(dest.name+".sha256")
    body=(h.hexdigest()+"  "+dest.name+"\n").encode()
    if not side.exists():
        with side.open("xb") as f:
            f.write(body)
    check(side.read_bytes()==body,"different existing SHA file")
    print(dest,h.hexdigest(),dest.stat().st_size)


if __name__=="__main__":
    archive()