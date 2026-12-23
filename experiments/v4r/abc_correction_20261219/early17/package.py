"""Bundle only this completed Early17 run. Refuse to replace any earlier archive."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from ars17.archive import scan
from .offline_check import CORE, check, digest, parse, safe, sha, verify

SRC = Path(__file__).resolve().parent
ROOT = Path(os.environ["EARLY17_ROOT"]).resolve()
ARS = Path(os.environ["ARS17_ROOT"]).resolve()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=SRC).decode().strip()


def index_files():
    check(not git("status", "--porcelain", "--", "."), "commit Early17 files before archiving")
    check(ROOT != ARS and (ROOT/"complete.json").is_file(), "not a completed Early17 run")
    check((ROOT/"review/实验总结.md").is_file(), "analysis missing")
    members = {}

    def add(name, source):
        check(safe(name) and name not in members, name)
        if isinstance(source, Path):
            check(source.is_file() and not source.is_symlink(), name)
        members[name] = source

    for f in ROOT.rglob("*"):
        if f.is_file():
            add("output/"+f.relative_to(ROOT).as_posix(), f)
    for f in SRC.rglob("*"):
        if f.is_file() and f.suffix in (".py", ".sh", ".sbatch", ".md"):
            add("early17/"+f.relative_to(SRC).as_posix(), f)
    for name in ("smoke.log","smoke.err","tests.txt","tests.log","tests.err","preflight.log"):
        p = ROOT.parent/name
        if p.is_file():
            add("checks/"+name, p)
    for p in (ROOT.parent/"smoke").glob("*.json.gz"):
        add("checks/smoke/"+p.name, p)

    # The verified cloud launch package predates one change to ars17/verify_pairs.py.
    # Always archive the file actually executed and keep any different local copy separately.
    cloud = ROOT/"cloud"
    driver = (cloud/"DRIVER_COMMIT").read_text().strip()
    check(driver == "490c1398eac9c116898cef15d91dc3471739941c", "unknown base driver")
    add("early17/revision.txt", cloud/"revision.txt")
    for manifest in ("launch.sha256", "checkpoint.sha256"):
        for line in (cloud/manifest).read_text().splitlines():
            wanted, name = line.split("  ")
            check(safe(name) and name.startswith(("app/", "ars17/", "inputs/", "sealed/")) or
                  name in ("center17.py", "DRIVER_COMMIT"), "unexpected source path")
            if name.startswith("sealed/"):
                add(name, ARS/name[7:])
            elif name == "DRIVER_COMMIT":
                add(name, cloud/name)
            else:
                path = SRC.parent/name
                if sha(path.read_bytes()) == wanted:
                    add(name, path)
                else:
                    check(name == "ars17/verify_pairs.py", "unexpected local source change "+name)
                    original = subprocess.check_output(["git","show",driver+":./"+name],cwd=SRC.parent)
                    check(sha(original) == wanted, "launch source mismatch")
                    add(name, original)
                    add("local/"+name, path)
    for path in (SRC.parent/"ars17").glob("*.py"):
        if "ars17/"+path.name not in members:
            add("ars17/"+path.name, path)
    return members


def contents(source):
    return source if isinstance(source, bytes) else source.read_bytes()


def archive():
    files = index_files()
    dest = ROOT.parent/"Early17_verified.zip"
    done = parse((ROOT/"complete.json").read_bytes())
    protocol = parse((ROOT/"protocol.json").read_bytes())
    hashes = {}
    for name, source in sorted(files.items()):
        data = contents(source)
        if not name.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
            if name.endswith(".gz"):
                # Fast prefilter includes every literal prefix checked by ars17.archive.scan.
                lowered = gzip.decompress(data).lower()
                if any(key in lowered for key in (b"http", b"password", b"token", b"secret", b"api_key",
                                                    b"mp_pw", b"-----begin", b"gh", b"authorization")):
                    scan(name, data)
            else:
                scan(name, data)
        hashes[name] = sha(data)
    manifest = dict(
        schema="early17_evidence/1", files=hashes, job=done["job"], flights=done["flights"],
        protocol=digest(protocol), model=done["model"], commit=git("rev-parse","HEAD"),
        physics_commit=CORE, seed=17, experiment=protocol["run_source"],
        instructions="Read output/review/实验总结.md. Check the unextracted ZIP using "
        "python early17/offline_check.py Early17_verified.zip with Python 3.10+ and NumPy 1.26.4 in a matching single-threaded BLAS runtime. "
        "The 120 repeat flights per controller represent 60 targets, each flown under two disturbances. "
        "The formal test set remains sealed. The archive contains the actual cloud launch files, "
        "the frozen backbone in sealed and the fitted selector in output/frozen.json. "
        "A differing local analysis helper is preserved under local. New simulations require "
        "external model assets, the matching compiled physics checkout and a new output directory.")
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            check(parse(z.read("manifest.json")) == manifest, "existing ZIP differs, refusing overwrite")
        verify(dest)
    else:
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix="early-package-") as tmp:
            temp = Path(tmp)/dest.name
            with zipfile.ZipFile(temp,"x",zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
                for name, source in sorted(files.items()):
                    mode = zipfile.ZIP_STORED if name.endswith((".gz",".png",".jpg",".pdf")) else zipfile.ZIP_DEFLATED
                    z.writestr(name, contents(source), compress_type=mode)
                z.writestr("manifest.json", json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2))
            verify(temp)
            if os.name == "nt":
                temp.rename(dest)
            else:
                os.link(temp,dest)
    h = hashlib.sha256()
    with dest.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024**2),b""):
            h.update(chunk)
    side = dest.with_name(dest.name+".sha256")
    body = (h.hexdigest()+"  "+dest.name+"\n").encode()
    if not side.exists():
        with side.open("xb") as f:
            f.write(body)
    check(side.read_bytes()==body,"different existing SHA file")
    print(dest,h.hexdigest(),dest.stat().st_size)


if __name__ == "__main__":
    archive()
