"""Make a portable research archive. Only the selected training evidence is included."""
import argparse
import hashlib
from pathlib import Path
import io
import json
import zipfile
from .audit import SNAPSHOT, PRIOR_DIGEST
from .design import check
from experiments.v4r.teacher_pairs32_20261216.protocol import read,sha,PANEL_FILE
from experiments.v4r.teacher_pairs32_20261216.audit import unpack


def r0_selection(snapshot,keys):
    """Retain the original checksum manifest and only the referenced teacher cases."""
    stream=io.BytesIO()
    root="results/morph/round_00/"
    with zipfile.ZipFile(snapshot) as z, zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED) as w:
        sums=z.read("SHA256SUMS")
        check(sha(sums)==SNAPSHOT,"bad source snapshot")
        hashes={name:v for v,name in (r.split("  ",1) for r in sums.decode().splitlines())}
        w.writestr("SHA256SUMS",sums)
        for name in ["index.json","binding.json"]+["records/"+k+".json.gz" for k in keys]:
            body=z.read(root+name)
            check(sha(body)==hashes[root+name],"teacher digest")
            w.writestr(root+name,body)
    return stream.getvalue()


def pack(arg):
    research=Path(__file__).parent
    project=research.parents[2]
    table={}
    summary=read(arg.report/"diagnostic.json")
    check(summary["flights"]==192 and summary["cases"]==96,"incomplete report")
    old=read(arg.prior/"complete.json",PRIOR_DIGEST)
    panel=read(arg.prior/"audit_panel.json",PANEL_FILE)
    keys=sorted(x["case"] for x in panel["rows"])
    with zipfile.ZipFile(arg.dest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as bundle:
        def store(name,b):
            check(name not in table and ".." not in name and not name.startswith("/"),"bad entry")
            table[name]=sha(b)
            bundle.writestr(name,b)
        for p in sorted(arg.report.iterdir()):
            if p.is_file() and p.suffix in {".md",".html",".json",".csv",".svg",".png"}:
                store("report/"+p.name,p.read_bytes())
        for k in ["complete.json","training_cases.csv","historical128.csv","label_audit.csv.gz","audit_panel.json"]:
            b=(arg.prior/k).read_bytes()
            if k!="complete.json":
                check(sha(b)==old["artifacts"][k],"bad precursor")
            store("prior/"+k,b)
        for k in ["rows9.json.gz","reference.json.gz"]:
            store("pairs/"+k,(arg.pairs/k).read_bytes())
        orig=arg.pairs/"verified/results"
        for p in sorted(orig.rglob("*.json*")):
            if p.is_file() and p.suffix in (".gz",".json"):
                store("pairs/verified/results/"+p.relative_to(orig).as_posix(),p.read_bytes())
        store("r0_32.zip",r0_selection(arg.snapshot,keys))
        for k in ["studyv1.tgz","evidence.tar.gz","trial-logs.tgz","tests.txt"]:
            b=(arg.trial/k).read_bytes()
            if k=="evidence.tar.gz":
                check(sha(b)==arg.digest,"different flight archive")
            store("trial/"+k,b)
        for k in ["resources.txt","job.out","job.err"]:
            store("trial/"+k,(arg.trial/"logs/auditlogs"/k).read_bytes())
        for p in [*sorted(research.glob("*.py")),research/"README_ZH.md",
                  *sorted(project.glob("tests/test_crossdiag*.py"))]:
            store("code/"+p.relative_to(project).as_posix(),p.read_bytes())
        store("README_ZH.md",(research/"README_ZH.md").read_bytes())
        store("identities.json",json.dumps(dict(analysis=arg.revision,flight=summary["source"],
                  simulator="ce9b98f8796396622d75f8ebaaaa1d35577384ab",job=39582139,
                  evidence_sha256=arg.digest,experiment=summary["experiment"],index=summary["index"]),
                  ensure_ascii=False,indent=2).encode())
        bundle.writestr("SHA256SUMS","".join(v+"  "+k+"\n" for k,v in sorted(table.items())))
    with zipfile.ZipFile(arg.dest) as z:
        check(len(table)+1==len(z.namelist())==len(set(z.namelist())) and
              all(sha(z.read(k))==v for k,v in table.items()),"package mismatch")
    digest=hashlib.sha256(arg.dest.read_bytes()).hexdigest()
    with arg.dest.with_suffix(".zip.sha256").open("x",encoding="ascii") as f:
        f.write(digest+"  "+arg.dest.name+"\n")
    print("VERIFIED",len(table),digest)


def replay(root,out):
    """Audit in an existing source checkout. Does not submit jobs or run flights."""
    from .audit import run
    from .report import report
    for line in (root/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest,name=line.split("  ",1)
        target=(root/name).resolve()
        check(target.is_relative_to(root.resolve()) and sha(target.read_bytes())==digest,"package hash")
    meta=read(root/"identities.json")
    out.mkdir(exist_ok=False)
    unpack(root/"trial/evidence.tar.gz",out/"raw",meta["evidence_sha256"])
    run(argparse.Namespace(root=out/"raw/results",prior=root/"prior",pairs=root/"pairs",
        snapshot=root/"r0_32.zip",out=out/"report",index=meta["index"],source=meta["flight"]))
    report(out/"report")
    check(read(out/"report/diagnostic.json")==read(root/"report/diagnostic.json"),"summary drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="cmd",required=True)
    make=sub.add_parser("pack")
    for name in ("report","trial","prior","pairs","snapshot","dest"):
        make.add_argument("--"+name,type=Path,required=True)
    for name in ("revision","digest"):
        make.add_argument("--"+name,required=True)
    review=sub.add_parser("replay")
    review.add_argument("root",type=Path)
    review.add_argument("out",type=Path)
    a=parser.parse_args()
    if a.cmd=="pack":
        pack(a)
    else:
        replay(a.root,a.out)
