"""Regenerate both read-only neural probes from the sealed pilot directory (Python 3.6+)."""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    data = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(data))
    print(path.name, sha(data))


def main(root, out):
    receipt = (root / "complete.json").read_bytes()
    if sha(receipt) != '3b61dc02a390ad79e7d1397652de7118d3575d4fbe6f076915d3ba57787c79bc':
        raise ValueError("evidence identity")
    done = json.loads(receipt.decode())

    def read(name):
        raw = (root / name).read_bytes()
        if sha(raw) != done["files"][name]:
            raise ValueError(name)
        return json.loads((gzip.decompress(raw) if name.endswith(".gz") else raw).decode())

    heads, frames = {}, {}
    for i, event in enumerate(read("history.json"), 1):
        tag = "r%02d" % i
        screen = event["screen"]
        protected = event.get("challenge", {}).get("protected", screen["proposal"])
        heads[i] = {}
        for role, identity in (("imitation", screen["imitation"]), ("protected", protected)):
            model = read("models/" + identity + ".json")
            if model["sha256"] != identity:
                raise ValueError("wrong model")
            cols = {h: model[h + "_head"] for h in ("plan", "correction")}
            cols["id"] = identity
            heads[i][role] = cols
        diag = read("fits/" + tag + ".json")["diagnostics"]
        # Preserve the original wire format. The redundant 'raw' in heads is
        # post-retention. The true unblended version is frames[i]['raw'] only.
        heads[i]["raw"] = diag["imitation_heads"]
        probes = []
        for j, row in enumerate(read("returns/" + tag + "/jobs.json")["selected"]):
            ref = read("returns/" + tag + "/%02d_ref.json.gz" % j)["record"]["data"]
            ix = row["index"]
            req = ref["requests"][4*ix:4*ix+4]
            steps = range(16*ix, 16*ix+4*len(req), 4)
            probes.append(dict(key=row["case"]["case_id"], idx=ix, req=req,
                               states=[None if k == 0 else ref["steps"][k-1][2:6] for k in steps],
                               prev=ref["execution"][16*ix-1]["cl_target"] if ix else None))
        frames[i] = dict(raw=diag["raw_imitation_heads"], probes=probes)
    out.mkdir(exist_ok=True, parents=True)
    write(out / 'heads48_audit.json.gz', heads)
    write(out / 'raw48_audit.json.gz', frames)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
