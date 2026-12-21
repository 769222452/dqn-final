"""Export the exact Linux density ratios for both reference and future inputs. No simulation."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from target_rl.scenario import density_field, scenario

def export(meta, path):
    assert hashlib.sha256(meta.read_bytes()).hexdigest()=="b5183d0bf41e31eeaa7a1631967207c9cdca6da2a236299d64081e9dc00a243a"
    identity = json.loads(meta.read_bytes())
    cfg=identity["config"]
    blocks=[]
    for start,n in ((18260400,60),(44600000,300),(44601000,100),(44602000,400)):
        for seed in range(start,start+n):
            f=np.asarray(density_field(scenario("L2",seed,cfg),cfg),dtype="<f8")
            assert f.shape==(2,641) and np.all(f[0]==5000*np.arange(641))
            if seed < 18260460:
                assert hashlib.sha256(f.tobytes()).hexdigest()==identity["fields"][str(seed)]
            blocks.append(f[1].tobytes())
    payload=b"".join(blocks)
    if not path.exists():
        with path.open("xb") as out:
            out.write(payload)
    assert path.read_bytes()==payload
    print("verified fields",len(blocks),len(set(blocks)),hashlib.sha256(payload).hexdigest())

if __name__=="__main__":
    export(*map(Path, sys.argv[1:]))
