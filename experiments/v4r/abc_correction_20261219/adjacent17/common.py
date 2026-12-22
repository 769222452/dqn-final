"""Read sealed center17 archives. New artifacts live outside the code and the old runs."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import csv, gzip, json, os, tarfile, time
import center17 as c
from center17 import ca, pc, np, check, digest, file_sha256, encode

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["ADJ17_ROOT"]).resolve()
OPS = OUT.parent
RUN = OPS/"gen15"/"verified"
ARM = "morph"
def read(p):
    return json.loads(p.read_bytes())

def save(p, data):
    b = encode(ca.json_value(data))
    if p.suffix == ".gz":
        b = gzip.compress(b, compresslevel=3, mtime=0)
    if p.exists():
        check(p.read_bytes()==b, f"Divergent artifact: {p.name}")
    else:
        c.atom(p,b)

def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def table(name, rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

META = read(RUN/"identity.json")
SUMMARY = read(RUN/"summary.json")
SPLITS = read(RUN/"cohorts.json")
check(META["id"]=="b9875ef9e0c5db6fb50621c8a54b9e4d4dd6c013df816745942584a45da7e9cb"
      and META["panels"]==digest(SPLITS) and SUMMARY["identity"]==META["id"]
      and META["config"]==c.CFG and META["teacher"]==c.teacher_model()["sha256"]
      and not META["test_access"] and c.CFG["actions"]["morph_levels"]==[0.,.2,.4,.6,.8,1.],
      "Not center17 v15")
check([len(SPLITS[n]) for n in ("fit","hold","dev")]==[120,40,120]
      and set(SPLITS)=={"fit","hold","dev"} and SPLITS==c.cohort(False), "Case drift")
CASES = {item["scenario"]["seed"]:item for split in SPLITS.values() for item in split}
check(len(CASES)==280,"Repeated scenarios")

def keys(split):
    return [z["scenario"]["seed"] for z in SPLITS[split]]

def root(v):
    return (OPS/("center17" if v==1 else "gen5" if v<=5 else "gen15"))/"verified"

@lru_cache(None)
def model(v):
    p = read(root(v)/ARM/f"policy_v{v:02}.json")
    check(p["sha256"]==SUMMARY["generations"][v-1]["policies"][ARM], "Bad model")
    return pc.verify_policy(p,cfg=c.CFG)

def archive(v,dev=False):
    folder = root(v)
    tar = folder.parent/"raw_39761520.tar" if v==1 else next(folder.parent.glob(f"*_raw{v}.tar"))
    phase = f"development_v{v:02}" if dev else f"round_{v-1:02}"
    path = folder/ARM/phase
    b = read(path/"binding.json")
    ckpt = v if dev else v-1
    split = SPLITS['dev'] if dev else SPLITS['fit']+SPLITS['hold']
    check(b==c.binding(read(folder/"identity.json")["id"],ARM,phase,split,model(ckpt) if ckpt else None), "collector identity")
    rows = list(map(json.loads,(path/"flights.jsonl").read_bytes().splitlines()))
    check(len(rows)==len(split) and [r["record_sha256"] for r in rows]==read(path/"index.json")["hashes"], "Archive length/hash list")
    with tarfile.open(tar) as f:
        for case, row in zip(split, rows, strict=True):
            name = case["case_id"]
            data = f.extractfile(f"{ARM}/{phase}/records/{name}.json.gz").read()
            check(row["case_id"]==name and c.sha(data)==row["record_sha256"], "Bad flight record")
            rec = json.loads(gzip.decompress(data))["data"]
            check(rec["case"]==case and rec["binding"]==b["sha"] and rec["row"]["G"]==row["G"]
                  and rec["row"]["hit"]==row["hit"] and rec["row"]["controller"].get("policy_sha256" if ckpt else "teacher_sha256")==b["controller"], "Archive row drift")
            yield row["seed"],rec

def evidence(row,case):
    c.validate_outcome(row,cfg=c.CFG)
    s=row["evidence_stats"]
    check(row["seed"]==case["scenario"]["seed"] and row["target_range_km"]==case["target"]["range_km"]
          and row["target_speed_mps"]==case["target"]["speed_mps"] and not s["oracle_accepted"]
          and not any(s["oracle_solver_calls"].values()), "Wrong task/chain")
    check(row["hit"]==(not row["failed"] and row["reason"]=="END" and row["t_end"]==1200
                         and not s["actual_truth_violation_steps"] and abs(row["dD_km"])<=5 and abs(row["dV_mps"])<=25),
          "Inconsistent hit")

def pool(items, func, workers=6):
    check(len(items)==len(set(items)), "Duplicated work item")
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as ex:
        fs={ex.submit(func,x):x for x in items}
        try:
            for j,f in enumerate(as_completed(fs),1):
                print(f"{j}/{len(fs)} {time.perf_counter()-start:.1f}s",fs[f],f.result(),flush=True)
        except BaseException:
            for f in fs:
                f.cancel()
            raise
