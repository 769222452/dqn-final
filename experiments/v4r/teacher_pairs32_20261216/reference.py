"""Generate training-reference hashes from original R9 files only."""
import gzip
import hashlib
import json
import sys
from pathlib import Path


def dump(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def write(folder, archive, dest):
    panel = json.loads((folder/"manifest.json").read_bytes())
    data = {}
    for k,h in sorted(panel["inputs"].items()):
        path = archive/"records"/(k+".json.gz")
        raw = path.read_bytes()
        if sha(raw)!=h:
            raise ValueError("wrong archive record")
        record = json.loads(gzip.decompress(raw))["data"]
        j = next((i for i,label in enumerate(record["labels"]) if i and
                  label[3]=="ACCEPTED_IMPROVEMENT"),None)
        positions = {}
        for i in ([0] if j is None else [0,j]):
            steps = record["steps"][16*i:]
            states = []
            for t in range(0,len(steps),4):
                e=steps[min(t+3,len(steps)-1)]
                states.append([e[1],*e[2:6],e[10],e[12]])
            obs,raw_plan,target,status,_ = record["labels"][i]
            positions[str(i)]=dict(obs_hash=sha(dump(obs)),raw=raw_plan,target=target,
                student=record["plans"][i][1],label=status,
                prior=None if not i else record["plans"][i-1][1],
                states=sha(dump(states)),plans=sha(dump(record["plans"][i:])),
                requests=sha(dump(record["requests"][i*4:])),
                execution=sha(dump(record["execution"][i*16:])))
        data[k]=dict(source=h, j=j,positions=positions, terminal=record["row"])
    with dest.open("xb") as f:
        f.write(gzip.compress(dump(data)))
    print("REFERENCE",len(data),sha(dest.read_bytes()))


if __name__=="__main__":
    write(*map(Path, sys.argv[1:]))
