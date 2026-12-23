"""Atomic single-flight checkpoints for the two post-training stages."""
from concurrent.futures import as_completed
from functools import lru_cache
import gzip
import json
import time
import traceback
from . import flights, refine_actor as actor
from .contract import ROOT, c, ca, pc, save, file_sha256, digest, check

def bundle(backbone,rule,experiment):
    body = dict(schema="adaptive17/refined_actor/1",backbone=backbone,rule=rule,experiment=experiment)
    return dict(**body,sha256=digest(body))


def restore(path,experiment,expected):
    a = c.read(path)
    check(bundle(a["backbone"],a["rule"],experiment)==a and a["sha256"]==expected,
          "wrong policy, timing rule or experiment")
    p=pc.verify_policy(a["backbone"],cfg=c.CFG)
    check(p["seed"]==17 and p["drag_model"]==c.teacher_model() and
          p["fit_identity"]["arm"]=="morph","unexpected controller")
    return p,a["rule"]


@lru_cache(maxsize=16)
def _model(key,h):
    return restore(ROOT/"actors"/(h+".json"),key,h)


def _file(tag,name,seed):
    return ROOT/"flights"/tag/name/f"{seed}.json.gz"


def _read(path,identity):
    raw=gzip.decompress(path.read_bytes())
    packet=json.loads(raw,object_pairs_hook=flights._unique_keys)
    d=packet["data"]
    check(packet==dict(identity=identity,digest=digest(d),data=d),"flight identity mismatch")
    return d


def _work(tag,key,name,h,point,readonly):
    from os import getpid
    case=point["case"]
    seed=case["scenario"]["seed"]
    path=_file(tag,name,seed)
    identity=dict(experiment=key,stage=tag,role=name,actor=h,point=point)
    try:
        check(not (ROOT/"STOP").exists(),"STOP")
        p,rule=_model(key,h)
        if path.exists():
            d=_read(path,identity)
            actor.validate(d,case,p,rule)
        else:
            check(not readonly,"missing verified flight")
            d=actor.simulate(case,p,rule)
            actor.validate(d,case,p,rule)
            payload=c.encode(dict(identity=identity,digest=digest(d),data=d))
            c.atom(path,gzip.compress(payload,compresslevel=2,mtime=0))
            check(gzip.decompress(path.read_bytes())==payload,"flight readback mismatch")
        active=d["relay"]["active"]
        row=dict(d["row"],start_s=active[0] if active else None,
                 duration_s=active[2][1] if active else None)
        return row, file_sha256(path), getpid()
    except BaseException:
        if not readonly:
            msg=dict(identity=identity,trace=traceback.format_exc())
            if "d" in locals():
                msg["data"]=d
            c.atom(ROOT/"errors"/f"{tag}_{name}_{seed}_{time.time_ns()}.json.gz",
                   gzip.compress(c.encode(msg),mtime=0))
        raise


class Ledger:
    def __init__(self,key,pool,readonly=False):
        self.key,self.pool,self.readonly=key,pool,readonly
        self.blocks={}
        self.total=0

    def publish(self,path,record):
        if self.readonly:
            check(path.read_bytes()==c.encode(ca.json_value(record)),"changed checkpoint "+path.name)
        else:
            save(path,record)

    def flight(self,tag,name,seed):
        b=self.blocks[tag]
        point=b["points"][seed]
        path=_file(tag,name,seed)
        check(file_sha256(path)==b["hashes"][name][seed],"changed trajectory")
        return _read(path,dict(experiment=self.key,stage=tag,role=name,actor=b["roles"][name],point=point))

    def batch(self,tag,points,models):
        check(tag not in self.blocks and points and models,"duplicate or empty batch")
        roles={}
        for name,(p,rule) in models.items():
            a=bundle(p,rule,self.key)
            h=a["sha256"]
            self.publish(ROOT/"actors"/(h+".json"),a)
            roles[name]=h
        index={v["case"]["scenario"]["seed"]:v for v in points}
        check(len(index)==len(points),"duplicate field")
        spec=dict(key=self.key,tag=tag,roles=roles,points=points)
        folder=ROOT/"batches"/tag
        self.publish(folder/"jobs.json",spec)
        seal=folder/"receipt.json"
        sealed=seal.exists()
        check(not self.readonly or sealed,"missing batch")
        rows={m:{} for m in roles}
        digests={m:{} for m in roles}
        pending={self.pool.submit(_work,tag,self.key,m,h,v,self.readonly or sealed):(m,s)
                 for s,v in index.items() for m,h in roles.items()}
        print("BATCH",tag,len(pending),flush=True)
        try:
            for j,future in enumerate(as_completed(pending),1):
                m,s=pending[future]
                r,sha,pid=future.result()
                check(r["seed"]==s and r["case_id"]==index[s]["case"]["case_id"]
                      and r["controller"]["policy_sha256"]==models[m][0]["sha256"],"mispaired worker")
                rows[m][s]=r
                digests[m][s]=sha
                if not self.readonly:
                    print("FLIGHT",tag,j,len(pending),m,s,r["failure_category"],pid,round(r["wall_s"],3),flush=True)
        except BaseException:
            for f in pending:f.cancel()
            raise
        ordered={m:[a[s] for s in index] for m,a in rows.items()}
        self.publish(seal,dict(spec=digest(spec),n=len(pending),rows=digest(ordered),
                               files={m:[a[s] for s in index] for m,a in digests.items()}))
        self.blocks[tag]=dict(hashes=digests,roles=roles,points=index)
        self.total+=len(pending)
        print("VERIFIED",tag,len(pending),flush=True)
        return ordered
