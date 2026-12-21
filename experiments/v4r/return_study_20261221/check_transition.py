"""Isolated base replay at a known active transition. No correction training."""
from pathlib import Path
from run import arguments
from return_study.identity import TIMES, open_study, policies
from return_study.trajectory import simulate, validate
from return_study.records import load, digest, encode, put, require, store, unpack, sha


def exercise(folder):
    study=unpack((folder/"study.json").read_bytes())
    sig=study["identity"]
    spec=open_study(folder,sig,live=True)
    require(spec["profile"]=="cross","needs the engineering cross manifest")
    actor=policies(folder)["v12"]
    case=next(x for x in spec["cases"]["fit"] if x["case_id"]=="cross_fit_42900009_0")
    key=dict(case=digest(case),source=sha(Path(__file__).read_bytes()),actor=actor["sha256"],
             check_times=TIMES["full"],purpose="locked transition exact replay")
    dest=folder/"lock_check"
    put(dest/"binding.json",encode(dict(identity=sig,key=key)))
    records=[]
    parent=None
    t=48
    for step in ("original","replay"):
        kw=dict(collect=True) if parent is None else dict(parent=parent,t=t,slot=0)
        args=(case,actor,TIMES["full"])
        path=dest/(step+".json.gz")
        if not path.exists():
            d=simulate(*args,**kw)
            store(path,sig,key | dict(step=step),d)
        d,checksum=load(path,sig,key | dict(step=step))
        validate(d,*args,**kw)
        first=d["windows"][0]
        info=first["obs"]["diagnostics"][0]
        tx=d["transactions"][t//3]
        require(first["t"]==t and info["locked"] and tx["transition_locked"]
                and 0<tx["fraction_start"]<1,"no active transition")
        records.append(dict(step=step,receipt=checksum,remaining_s=info["transition_remaining_s"],
                            t=t,fraction=tx["fraction_start"],G=d["row"]["G"],hit=d["row"]["hit"]))
        parent=d
    put(dest/"verified.json",encode(records))
    print(records)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    exercise(cli.parse_args().folder.resolve())
